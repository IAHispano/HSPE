"""HSPE-TCN neural pitch extractor architecture (ONNX-CPU NCHWc-ReLU optimized).

Key CPU-speed + accuracy engineering choices (verified via ONNX Runtime node profiling):
  - Pure ReLU activations in the 2D backbone -> fuses natively into AVX2 Conv2d_nchwc!
  - Cache-friendly slim residual blocks (no 2x channel blowup that thrashes L2 cache).
  - Strategic mid-backbone Temporal Context FiLM (captures SNR/reverb/envelope context
    without breaking NCHWc fusion on every single block).
  - Supports:
      * Offline TimeSym mode (even-symmetric temporal kernels -> 0.00 ms chirp lag)
      * Realtime Causal mode (<= 30-40 ms bounded lookahead for live streaming)
      * Optional FrequencySubsampleBiGRU for direct TCN vs. BiGRU ablation
"""

from __future__ import annotations

import dataclasses
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import (
    C1_HZ,
    DEFAULT_HARMONICS,
    DEFAULT_HOP_SIZE,
    DEFAULT_PHASE_HARMONICS,
    DEFAULT_PHASE_WINDOWS,
    DEFAULT_WINDOWS,
    SAMPLE_RATE,
    HSPEFrontend,
)


def expand_time_symmetry(weight: torch.Tensor) -> torch.Tensor:
    if weight.shape[-1] == 1:
        return weight
    tail = weight[..., 1:]
    return torch.cat([tail.flip(-1), weight[..., :1], tail], dim=-1)


class TimeSymConv2d(nn.Conv2d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        kt = self.weight.shape[-1]
        half = kt // 2 + 1
        w = torch.empty(*self.weight.shape[:-1], half)
        nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._conv_forward(x, expand_time_symmetry(self.weight), self.bias)


class TimeSymConv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        kt = self.weight.shape[-1]
        half = kt // 2 + 1
        w = torch.empty(*self.weight.shape[:-1], half)
        nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._conv_forward(x, expand_time_symmetry(self.weight), self.bias)


class TemporalConv2d(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_t: int,
        dilation_t: int = 1,
        groups: int = 1,
        causal: bool = False,
        future_taps: int = 0,
        time_sym: bool = True,
    ):
        super().__init__()
        self.causal = causal
        self.span = (kernel_t - 1) * dilation_t
        if causal:
            self.pad_right = min(int(future_taps), self.span)
            self.pad_left = self.span - self.pad_right
            self.conv = nn.Conv2d(
                channels,
                channels,
                kernel_size=(1, kernel_t),
                padding=(0, 0),
                dilation=(1, dilation_t),
                groups=groups,
                bias=False,
            )
        else:
            self.pad_left = 0
            self.pad_right = 0
            cls = TimeSymConv2d if time_sym else nn.Conv2d
            self.conv = cls(
                channels,
                channels,
                kernel_size=(1, kernel_t),
                padding=(0, self.span // 2),
                dilation=(1, dilation_t),
                groups=groups,
                bias=False,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal:
            x = F.pad(x, (self.pad_left, self.pad_right, 0, 0))
        return self.conv(x)


class TemporalConv1d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_t: int,
        dilation_t: int = 1,
        groups: int = 1,
        causal: bool = False,
        future_taps: int = 0,
        time_sym: bool = True,
        bias: bool = False,
    ):
        super().__init__()
        self.causal = causal
        self.span = (kernel_t - 1) * dilation_t
        if causal:
            self.pad_right = min(int(future_taps), self.span)
            self.pad_left = self.span - self.pad_right
            self.conv = nn.Conv1d(
                in_ch,
                out_ch,
                kernel_size=kernel_t,
                padding=0,
                dilation=dilation_t,
                groups=groups,
                bias=bias,
            )
        else:
            self.pad_left = 0
            self.pad_right = 0
            cls = TimeSymConv1d if time_sym else nn.Conv1d
            self.conv = cls(
                in_ch,
                out_ch,
                kernel_size=kernel_t,
                padding=self.span // 2,
                dilation=dilation_t,
                groups=groups,
                bias=bias,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal:
            x = F.pad(x, (self.pad_left, self.pad_right))
        return self.conv(x)


class HarmoTemporalBlock(nn.Module):
    """Slim, NCHWc-ReLU-fusible 2D Harmo-Temporal residual block.

    Uses fused Conv+ReLU chains (no 2x channel blowup) for ~3x faster 1-core CPU ONNX
    execution while preserving wide frequency+temporal receptive fields.
    """

    def __init__(
        self,
        channels: int,
        freq_kernel: int = 7,
        freq_dilation: int = 1,
        time_kernel: int = 5,
        time_dilation: int = 1,
        causal: bool = False,
        future_taps: int = 0,
        use_film: bool = False,
        time_sym: bool = True,
    ):
        super().__init__()
        pad_f = (freq_kernel // 2) * freq_dilation
        self.dw_freq = nn.Conv2d(
            channels,
            channels,
            kernel_size=(freq_kernel, 1),
            padding=(pad_f, 0),
            dilation=(freq_dilation, 1),
            groups=channels,
            bias=False,
        )
        self.dw_time = TemporalConv2d(
            channels,
            kernel_t=time_kernel,
            dilation_t=time_dilation,
            groups=channels,
            causal=causal,
            future_taps=future_taps,
            time_sym=time_sym,
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

        self.use_film = use_film
        if use_film:
            self.film_net = nn.Sequential(
                TemporalConv1d(
                    channels * 2,
                    channels,
                    kernel_t=5,
                    dilation_t=max(1, time_dilation),
                    causal=causal,
                    future_taps=0,
                    time_sym=time_sym,
                    bias=True,
                ),
                nn.ReLU(inplace=True),
                nn.Conv1d(channels, channels * 2, kernel_size=1),
            )
            nn.init.zeros_(self.film_net[-1].weight)
            nn.init.zeros_(self.film_net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.dw_time(self.dw_freq(x))))
        h = self.bn2(self.pw(h))
        if self.use_film:
            ctx = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
            gb = self.film_net(ctx)
            gamma, beta = gb.chunk(2, dim=1)
            h = h * (1.0 + 0.5 * torch.tanh(gamma[:, :, None, :])) + beta[:, :, None, :]
        return F.relu(x + h)


def recurrent_context(gru: nn.GRU, seq: torch.Tensor, symmetric: bool) -> torch.Tensor:
    """Pool both time orientations before the projection, sharing the entire GRU."""
    if not symmetric:
        return gru(seq)[0]
    # A bidirectional GRU alone has distinct parameters for the two directions.
    # F(x) = (G(x) + reverse(G(reverse(x)))) / 2 commutes with time reversal.
    paired = torch.cat((seq, seq.flip(1)), dim=0)
    original, reversed_input = gru(paired)[0].chunk(2, dim=0)
    return 0.5 * (original + reversed_input.flip(1))


class FrequencySubsampleBiGRU(nn.Module):
    """Lightweight frequency-pooled bidirectional (or causal) GRU context modulator."""

    def __init__(
        self,
        channels: int,
        n_freq: int,
        gru_hidden: int = 96,
        causal: bool = False,
        symmetric: bool = False,
    ):
        super().__init__()
        self.symmetric = symmetric
        self.pool_stride = 4
        pooled_f = math.ceil(n_freq / self.pool_stride)
        self.down = nn.Sequential(
            nn.Conv2d(channels, 8, kernel_size=(5, 1), stride=(self.pool_stride, 1), padding=(2, 0), bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )
        in_dim = 8 * pooled_f
        self.gru = nn.GRU(
            input_size=in_dim,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=not causal,
        )
        out_dim = gru_hidden * (1 if causal else 2)
        self.proj = nn.Sequential(
            nn.Linear(out_dim, channels * pooled_f),
            nn.ReLU(inplace=True),
        )
        self.channels = channels
        self.pooled_f = pooled_f
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, F_len, T = x.shape
        d = self.down(x)
        seq = d.permute(0, 3, 1, 2).reshape(B, T, -1)
        out = recurrent_context(self.gru, seq, self.symmetric)
        out = self.proj(out)
        out = out.reshape(B, T, C, self.pooled_f).permute(0, 2, 3, 1)
        up = F.interpolate(out, size=(F_len, T), mode="bilinear", align_corners=False)
        return F.relu(x + self.bn(up))


@dataclasses.dataclass
class HSPEConfig:
    sample_rate: int = SAMPLE_RATE
    hop_size: int = DEFAULT_HOP_SIZE
    windows: Tuple[int, ...] = DEFAULT_WINDOWS
    phase_windows: Tuple[int, ...] = DEFAULT_PHASE_WINDOWS
    bpo: int = 36
    fmin: float = C1_HZ
    fmax_pitch: float = 2134.0
    harmonics: Tuple[float, ...] = DEFAULT_HARMONICS
    phase_harmonics: Tuple[float, ...] = DEFAULT_PHASE_HARMONICS
    use_harmonic_stack: bool = True

    channels: int = 24
    proj_channels: int = 8
    conf_channels: int = 32

    # Block spec: (freq_kernel, freq_dilation_mode, time_kernel, time_dilation, future_taps, use_film)
    # freq_dilation_mode: int >= 1, or -1 meaning exact octave (d = bpo)
    blocks: Tuple[Tuple[int, int, int, int, int, bool], ...] = (
        (7, 1, 5, 1, 0, False),
        (5, -1, 3, 1, 0, False),   # exact octave harmonic check (d = bpo)
        (7, 1, 5, 2, 0, False),
        (7, 2, 5, 4, 0, True),     # strategic mid-network global temporal FiLM context
        (5, -1, 5, 8, 0, False),   # wide temporal + exact octave check
        (7, 1, 5, 2, 0, False),
    )

    causal: bool = False
    use_bigru: bool = False
    symmetric_bigru: bool = False
    bigru_hidden: int = 96
    use_rich_conf: bool = True
    decode_window: int = 1

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, tuple):
                d[k] = [list(x) if isinstance(x, tuple) else x for x in v]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "HSPEConfig":
        dd = dict(d)
        for k in ("windows", "phase_windows", "harmonics", "phase_harmonics"):
            if k in dd and isinstance(dd[k], list):
                dd[k] = tuple(dd[k])
        if "blocks" in dd and isinstance(dd["blocks"], list):
            dd["blocks"] = tuple(tuple(x) for x in dd["blocks"])
        return cls(**dd)


class HSPENet(nn.Module):
    """HSPE-TCN: Multi-res complex harmonic-valley front-end + NCHWc-fast factorized TCN."""

    def __init__(self, cfg: Optional[HSPEConfig] = None):
        super().__init__()
        self.cfg = cfg or HSPEConfig()
        c = self.cfg
        if c.symmetric_bigru and (c.causal or not c.use_bigru):
            raise ValueError("symmetric_bigru requires a noncausal BiGRU")

        self.frontend = HSPEFrontend(
            sample_rate=c.sample_rate,
            hop_size=c.hop_size,
            windows=c.windows,
            phase_windows=c.phase_windows,
            bpo=c.bpo,
            fmin=c.fmin,
            fmax_pitch=c.fmax_pitch,
            harmonics=c.harmonics,
            phase_harmonics=c.phase_harmonics,
            causal=c.causal,
            use_harmonic_stack=c.use_harmonic_stack,
        )
        self.n_pitch = self.frontend.n_pitch
        self.bpo = c.bpo
        self.d_fifth = max(1, round(c.bpo * math.log2(1.5)))

        self.stem = nn.Sequential(
            nn.Conv2d(self.frontend.out_channels, c.channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(c.channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                c.channels,
                c.channels,
                kernel_size=(5, 1),
                padding=(2, 0),
                groups=c.channels,
                bias=False,
            ),
            TemporalConv2d(
                c.channels,
                kernel_t=3,
                dilation_t=1,
                groups=c.channels,
                causal=c.causal,
                future_taps=0,
            ),
            nn.BatchNorm2d(c.channels),
            nn.ReLU(inplace=True),
        )

        block_list = []
        for fk, fd_mode, tk, td, ft, ufilm in c.blocks:
            fd = c.bpo if fd_mode == -1 else int(fd_mode)
            block_list.append(
                HarmoTemporalBlock(
                    channels=c.channels,
                    freq_kernel=fk,
                    freq_dilation=fd,
                    time_kernel=tk,
                    time_dilation=td,
                    causal=c.causal,
                    future_taps=ft,
                    use_film=bool(ufilm),
                    time_sym=not c.causal,
                )
            )
        self.blocks = nn.ModuleList(block_list)

        self.bigru = (
            FrequencySubsampleBiGRU(
                channels=c.channels,
                n_freq=self.frontend.out_freq_bins,
                gru_hidden=c.bigru_hidden,
                causal=c.causal,
                symmetric=c.symmetric_bigru,
            )
            if c.use_bigru
            else None
        )

        self.proj = nn.Sequential(
            nn.Conv2d(c.channels, c.proj_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(c.proj_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                c.proj_channels,
                c.proj_channels,
                kernel_size=(5, 1),
                padding=(2, 0),
                groups=c.proj_channels,
                bias=False,
            ),
            nn.BatchNorm2d(c.proj_channels),
            nn.ReLU(inplace=True),
        )

        self.pitch_head = nn.Conv2d(c.proj_channels, 1, kernel_size=1)

        self.conf_freq_conv = nn.Conv2d(
            c.proj_channels, c.proj_channels, kernel_size=(5, 1), padding=(2, 0)
        )
        if c.use_rich_conf:
            conf_in = 2 * c.proj_channels + 4 + self.frontend.aux_cue_channels
        else:
            conf_in = c.proj_channels + len(c.windows)

        self.conf_head = nn.Sequential(
            TemporalConv1d(
                conf_in,
                c.conf_channels,
                kernel_t=5,
                dilation_t=1,
                causal=c.causal,
                future_taps=0,
                time_sym=not c.causal,
                bias=False,
            ),
            nn.BatchNorm1d(c.conf_channels),
            nn.ReLU(inplace=True),
            TemporalConv1d(
                c.conf_channels,
                c.conf_channels,
                kernel_t=5,
                dilation_t=2,
                causal=c.causal,
                future_taps=0,
                time_sym=not c.causal,
                bias=False,
            ),
            nn.BatchNorm1d(c.conf_channels),
            nn.ReLU(inplace=True),
            TemporalConv1d(
                c.conf_channels,
                c.conf_channels,
                kernel_t=3,
                dilation_t=4,
                causal=c.causal,
                future_taps=0,
                time_sym=not c.causal,
                bias=False,
            ),
            nn.BatchNorm1d(c.conf_channels),
            nn.ReLU(inplace=True),
        )
        self.correctness_out = nn.Conv1d(c.conf_channels, 1, kernel_size=1)
        self.voicing_out = nn.Conv1d(c.conf_channels, 1, kernel_size=1)

    @property
    def pitch_bin_centers(self) -> torch.Tensor:
        return self.frontend.pitch_bin_centers

    @property
    def log_pitch_centers(self) -> torch.Tensor:
        return self.frontend.log_pitch_centers

    def forward_features(
        self, feats: torch.Tensor, aux_cues: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.stem(feats)
        for blk in self.blocks:
            h = blk(h)
        if self.bigru is not None:
            h = self.bigru(h)

        h = self.proj(h)[:, :, : self.n_pitch, :]
        z_map = self.pitch_head(h).squeeze(1)

        ch = self.conf_freq_conv(h)
        ch_max = ch.amax(dim=2)

        if self.cfg.use_rich_conf:
            z_f32 = z_map.float()
            log_p = F.log_softmax(z_f32, dim=1)
            p = log_p.exp()
            ch_att = (ch.float() * p.unsqueeze(1)).sum(dim=2)
            neg_ent = (p * log_p).sum(dim=1, keepdim=True)
            z_margin = (z_f32.amax(dim=1, keepdim=True) - z_f32.mean(dim=1, keepdim=True)) * 0.1
            oct_comp = (p[:, : -self.bpo, :] * p[:, self.bpo :, :]).sum(dim=1, keepdim=True)
            fifth_comp = (p[:, : -self.d_fifth, :] * p[:, self.d_fifth :, :]).sum(dim=1, keepdim=True)
            c_in = torch.cat(
                [
                    ch_att.to(ch_max.dtype),
                    ch_max,
                    neg_ent.to(ch_max.dtype),
                    z_margin.to(ch_max.dtype),
                    oct_comp.to(ch_max.dtype),
                    fifth_comp.to(ch_max.dtype),
                    aux_cues.to(ch_max.dtype),
                ],
                dim=1,
            )
        else:
            c_in = torch.cat([ch_max, aux_cues[:, : len(self.cfg.windows), :].to(ch_max.dtype)], dim=1)

        cf = self.conf_head(c_in)
        corr_logit = self.correctness_out(cf).squeeze(1)
        voic_logit = self.voicing_out(cf).squeeze(1)
        return z_map.transpose(1, 2), corr_logit, voic_logit

    def forward(
        self, audio: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats, aux_cues = self.frontend(audio)
        return self.forward_features(feats, aux_cues)

    def receptive_field_frames(self) -> Tuple[int, int]:
        """Convolutional context through the confidence head, excluding STFT and GRU."""
        left = 2 if self.cfg.causal else 1
        right = 0 if self.cfg.causal else 1
        for _fk, _fd, tk, td, ft, _uf in self.cfg.blocks:
            span = (tk - 1) * td
            if self.cfg.causal:
                r = min(ft, span)
                l = span - r
            else:
                l = span // 2
                r = span // 2
            left += l
            right += r
            if _uf:
                # FiLM conditions on the block output through a second temporal conv.
                film_span = 4 * max(1, td)
                left += film_span if self.cfg.causal else film_span // 2
                right += 0 if self.cfg.causal else film_span // 2
        for layer in self.conf_head:
            if isinstance(layer, TemporalConv1d):
                left += layer.span if self.cfg.causal else layer.span // 2
                right += 0 if self.cfg.causal else layer.span // 2
        return left, right


def decode_pitch_hz(
    logits: torch.Tensor,
    log_centers: torch.Tensor,
    decode_window: int = 1,
    fmin: Optional[float] = None,
    fmax: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n_pitch = logits.shape[-1]
    lc = log_centers.to(device=logits.device, dtype=torch.float64)

    if fmin is not None or fmax is not None:
        lo = math.log(fmin) if fmin is not None else -math.inf
        hi = math.log(fmax) if fmax is not None else math.inf
        inside = (lc >= lo) & (lc <= hi)
        best_all = logits.argmax(dim=-1)
        in_band = inside[best_all]
        masked_logits = logits.masked_fill(~inside, float("-inf"))
    else:
        in_band = torch.ones(logits.shape[:-1], dtype=torch.bool, device=logits.device)
        masked_logits = logits

    off = torch.arange(-decode_window, decode_window + 1, device=logits.device)
    peak = masked_logits.argmax(dim=-1, keepdim=True)
    pos = peak + off
    padded = F.pad(masked_logits, (decode_window, decode_window), value=float("-inf"))
    local_logits = padded.gather(-1, pos + decode_window).double()
    weights = F.softmax(local_logits, dim=-1)
    local_lc = lc[pos.clamp(0, n_pitch - 1)]
    log_f0 = (weights * local_lc).sum(dim=-1)
    return torch.exp(log_f0), in_band
