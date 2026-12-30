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
import warnings
from typing import Dict, List, Optional, Tuple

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


@torch.jit.script
def _clipped_gru_dir(
    x: torch.Tensor,
    h0: torch.Tensor,
    w_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_ih: torch.Tensor,
    b_hh: torch.Tensor,
    clip: float,
    reverse: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch equivalent of ONNX GRU with linear_before_reset=1 and clip=clip."""
    H = h0.shape[1]
    T = x.shape[1]
    gx = F.linear(x, w_ih, b_ih)
    if reverse:
        gx = gx.flip(1)
    h = h0
    outs = torch.jit.annotate(List[torch.Tensor], [])
    w_hh_t = w_hh.t()
    for t in range(T):
        gxt = gx[:, t, :]
        gh = torch.addmm(b_hh, h, w_hh_t)
        rz = torch.clamp(gxt[:, : 2 * H] + gh[:, : 2 * H], -clip, clip)
        r = torch.sigmoid(rz[:, :H])
        z = torch.sigmoid(rz[:, H : 2 * H])
        n = torch.tanh(torch.clamp(gxt[:, 2 * H :] + r * gh[:, 2 * H :], -clip, clip))
        h = (1.0 - z) * n + z * h
        outs.append(h)
    out = torch.stack(outs, dim=1)
    if reverse:
        out = out.flip(1)
    return out, h


def run_clipped_gru(
    gru: nn.GRU,
    x: torch.Tensor,
    h0: Optional[torch.Tensor] = None,
    clip: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run an nn.GRU with symmetric gate/candidate pre-activation clipping matching ONNX GRU.clip."""
    orig_dtype = x.dtype
    B, _T, _D = x.shape
    H = gru.hidden_size
    n_dir = 2 if gru.bidirectional else 1
    in_inf = torch.is_inference_mode_enabled()
    ctx = torch.inference_mode(False) if in_inf else torch.enable_grad() if torch.is_grad_enabled() else torch.no_grad()
    with ctx, torch.amp.autocast(device_type=x.device.type, enabled=False):
        with torch.no_grad() if in_inf else torch.enable_grad() if torch.is_grad_enabled() else torch.no_grad():
            cur = x.float().clone() if in_inf else x.float()
            if h0 is None:
                h0_eff = cur.new_zeros((gru.num_layers * n_dir, B, H))
            else:
                h0_eff = h0.to(dtype=torch.float32, device=x.device)
                if in_inf:
                    h0_eff = h0_eff.clone()
            hn_list: List[torch.Tensor] = []
            for l in range(gru.num_layers):
                of, hf = _clipped_gru_dir(
                    cur,
                    h0_eff[l * n_dir],
                    getattr(gru, f"weight_ih_l{l}").float(),
                    getattr(gru, f"weight_hh_l{l}").float(),
                    getattr(gru, f"bias_ih_l{l}").float(),
                    getattr(gru, f"bias_hh_l{l}").float(),
                    clip,
                    False,
                )
                hn_list.append(hf)
                if gru.bidirectional:
                    ob, hb = _clipped_gru_dir(
                        cur,
                        h0_eff[l * n_dir + 1],
                        getattr(gru, f"weight_ih_l{l}_reverse").float(),
                        getattr(gru, f"weight_hh_l{l}_reverse").float(),
                        getattr(gru, f"bias_ih_l{l}_reverse").float(),
                        getattr(gru, f"bias_hh_l{l}_reverse").float(),
                        clip,
                        True,
                    )
                    hn_list.append(hb)
                    cur = torch.cat([of, ob], dim=-1)
                else:
                    cur = of
            return cur.to(orig_dtype), torch.stack(hn_list, dim=0)


def run_gru_with_gates(
    gru: nn.GRU,
    x: torch.Tensor,
    h0: Optional[torch.Tensor] = None,
    collect_z: bool = False,
    clip: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    """Run an nn.GRU and optionally return exact pre-sigmoid update-gate logits per layer/direction."""
    if clip > 0.0:
        out, hn = run_clipped_gru(gru, x, h0=h0, clip=clip)
        return out, hn, []
    if not collect_z:
        out, hn = gru(x, h0)
        return out, hn, []

    B, _T, _D = x.shape
    H = gru.hidden_size
    n_dir = 2 if gru.bidirectional else 1
    if h0 is None:
        h0_eff = x.new_zeros((gru.num_layers * n_dir, B, H))
    else:
        h0_eff = h0.to(dtype=x.dtype, device=x.device)

    az_list: List[torch.Tensor] = []
    if gru.num_layers == 1:
        out, hn = gru(x, h0_eff)
        w_ih, w_hh = gru.weight_ih_l0, gru.weight_hh_l0
        b_ih, b_hh = gru.bias_ih_l0, gru.bias_hh_l0
        hf = out[..., :H]
        hf_prev = torch.cat([h0_eff[0:1].transpose(0, 1), hf[:, :-1, :]], dim=1)
        az_list.append(
            F.linear(x, w_ih[H : 2 * H], b_ih[H : 2 * H])
            + F.linear(hf_prev, w_hh[H : 2 * H], b_hh[H : 2 * H])
        )
        if gru.bidirectional:
            w_ih_r, w_hh_r = gru.weight_ih_l0_reverse, gru.weight_hh_l0_reverse
            b_ih_r, b_hh_r = gru.bias_ih_l0_reverse, gru.bias_hh_l0_reverse
            hb = out[..., H:]
            hb_prev = torch.cat([hb[:, 1:, :], h0_eff[1:2].transpose(0, 1)], dim=1)
            az_list.append(
                F.linear(x, w_ih_r[H : 2 * H], b_ih_r[H : 2 * H])
                + F.linear(hb_prev, w_hh_r[H : 2 * H], b_hh_r[H : 2 * H])
            )
        return out, hn, az_list

    cur = x
    hn_list: List[torch.Tensor] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for l in range(gru.num_layers):
            h0_l = h0_eff[l * n_dir : (l + 1) * n_dir].contiguous()
            w_f = [
                getattr(gru, f"weight_ih_l{l}"),
                getattr(gru, f"weight_hh_l{l}"),
                getattr(gru, f"bias_ih_l{l}"),
                getattr(gru, f"bias_hh_l{l}"),
            ]
            if gru.bidirectional:
                w_b = [
                    getattr(gru, f"weight_ih_l{l}_reverse"),
                    getattr(gru, f"weight_hh_l{l}_reverse"),
                    getattr(gru, f"bias_ih_l{l}_reverse"),
                    getattr(gru, f"bias_hh_l{l}_reverse"),
                ]
                params = w_f + w_b
            else:
                w_b = None
                params = w_f
            out_l, hn_l = torch._VF.gru(
                cur, h0_l, params, True, 1, 0.0, gru.training, gru.bidirectional, True
            )
            hn_list.append(hn_l)
            hf = out_l[..., :H]
            hf_prev = torch.cat([h0_l[0:1].transpose(0, 1), hf[:, :-1, :]], dim=1)
            az_list.append(
                F.linear(cur, w_f[0][H : 2 * H], w_f[2][H : 2 * H])
                + F.linear(hf_prev, w_f[1][H : 2 * H], w_f[3][H : 2 * H])
            )
            if w_b is not None:
                hb = out_l[..., H:]
                hb_prev = torch.cat([hb[:, 1:, :], h0_l[1:2].transpose(0, 1)], dim=1)
                az_list.append(
                    F.linear(cur, w_b[0][H : 2 * H], w_b[2][H : 2 * H])
                    + F.linear(hb_prev, w_b[1][H : 2 * H], w_b[3][H : 2 * H])
                )
            cur = out_l
    return cur, torch.cat(hn_list, dim=0), az_list


class CleanBiGRU(nn.Module):
    """Frequency-pooled BiGRU with pure NCHWc stride-k PixelShuffle upsampling (zero Resize)."""

    def __init__(
        self,
        channels: int,
        n_freq: int,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        pool_stride: int = 4,
        down_channels: int = 8,
        causal: bool = False,
        gru_clip: float = 0.0,
    ):
        super().__init__()
        self.channels = int(channels)
        self.n_freq = int(n_freq)
        self.pool_stride = int(pool_stride)
        self.down_channels = int(down_channels)
        self.gru_clip = float(gru_clip)
        self.pooled_f = math.ceil(n_freq / self.pool_stride)
        self.down = nn.Sequential(
            nn.Conv2d(channels, self.down_channels, kernel_size=(5, 1), stride=(self.pool_stride, 1), padding=(2, 0), bias=False),
            nn.BatchNorm2d(self.down_channels),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=self.down_channels * self.pooled_f,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=not causal,
        )
        self.out_dim = gru_hidden * (1 if causal else 2)
        self.proj = nn.Sequential(
            nn.Linear(self.out_dim, channels * self.pooled_f),
            nn.ReLU(inplace=True),
        )
        self.up_conv = nn.Conv2d(channels, channels * self.pool_stride, kernel_size=1, bias=False)
        self.up_bn = nn.BatchNorm2d(channels * self.pool_stride)

    def forward(
        self,
        x: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
        return_state: bool = False,
        collect_z: bool = False,
    ):
        B, C, F_len, T = x.shape
        d = self.down(x)
        seq = d.permute(0, 3, 1, 2).reshape(B, T, -1)
        gout, hn, az_list = run_gru_with_gates(
            self.gru, seq, h0=h0, collect_z=collect_z, clip=self.gru_clip
        )
        g2d = self.proj(gout).reshape(B, T, C, self.pooled_f).permute(0, 2, 3, 1)
        y = self.up_bn(self.up_conv(g2d))
        up = (
            y.reshape(B, C, self.pool_stride, self.pooled_f, T)
            .permute(0, 1, 3, 2, 4)
            .reshape(B, C, self.pooled_f * self.pool_stride, T)[:, :, :F_len, :]
        )
        out = F.relu(x + up)
        if return_state or collect_z:
            return out, gout, hn, az_list
        return out, gout


class SymSplitBiGRU(nn.Module):
    """Weight-tied bidirectional GRU: exact time-symmetric pitch path (0.00 ms chirp lag)
    with full directional [fwd, bwd] asymmetry exposed to the confidence head for echo rejection."""

    def __init__(
        self,
        channels: int,
        n_freq: int,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        pool_stride: int = 4,
        down_channels: int = 8,
    ):
        super().__init__()
        self.channels = int(channels)
        self.n_freq = int(n_freq)
        self.pool_stride = int(pool_stride)
        self.down_channels = int(down_channels)
        self.gru_hidden = int(gru_hidden)
        self.pooled_f = math.ceil(n_freq / self.pool_stride)
        self.down = nn.Sequential(
            nn.Conv2d(channels, self.down_channels, kernel_size=(5, 1), stride=(self.pool_stride, 1), padding=(2, 0), bias=False),
            nn.BatchNorm2d(self.down_channels),
            nn.ReLU(inplace=True),
        )
        grus = []
        in_dim = self.down_channels * self.pooled_f
        for _ in range(int(gru_layers)):
            grus.append(nn.GRU(input_size=in_dim, hidden_size=gru_hidden, num_layers=1, batch_first=True, bidirectional=False))
            in_dim = gru_hidden
        self.grus = nn.ModuleList(grus)
        self.out_dim = gru_hidden * 2  # directional [fwd, bwd] for confidence head
        self.proj = nn.Sequential(
            nn.Linear(gru_hidden, channels * self.pooled_f),
            nn.ReLU(inplace=True),
        )
        self.up_conv = nn.Conv2d(channels, channels * self.pool_stride, kernel_size=1, bias=False)
        self.up_bn = nn.BatchNorm2d(channels * self.pool_stride)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, C, F_len, T = x.shape
        d = self.down(x)
        h = d.permute(0, 3, 1, 2).reshape(B, T, -1)
        gout = None
        for i, g in enumerate(self.grus):
            paired = torch.cat((h, h.flip(1)), dim=0)
            fwd, bwd_rev = g(paired)[0].chunk(2, dim=0)
            bwd = bwd_rev.flip(1)
            h = 0.5 * (fwd + bwd)
            if i == len(self.grus) - 1:
                gout = torch.cat((fwd, bwd), dim=-1)
        g2d = self.proj(h).reshape(B, T, C, self.pooled_f).permute(0, 2, 3, 1)
        y = self.up_bn(self.up_conv(g2d))
        up = (
            y.reshape(B, C, self.pool_stride, self.pooled_f, T)
            .permute(0, 1, 3, 2, 4)
            .reshape(B, C, self.pooled_f * self.pool_stride, T)[:, :, :F_len, :]
        )
        return F.relu(x + up), gout


class FreqPixelShuffleUp(nn.Module):
    """Pure NCHWc-friendly 2x frequency upsampling via 1x1 Conv + channel-to-freq shuffle."""

    def __init__(self, in_ch: int, out_ch: int, target_f: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 2, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch * 2)
        self.out_ch = out_ch
        self.target_f = int(target_f)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.bn(self.conv(x))
        B, _, F_len, T = y.shape
        y = y.reshape(B, self.out_ch, 2, F_len, T).permute(0, 1, 3, 2, 4).reshape(B, self.out_ch, F_len * 2, T)
        return y[:, :, : self.target_f, :]


class PyramidBiGRU(nn.Module):
    """Frequency-pyramid bottleneck BiGRU returning both 2D residual and 1D sequence features."""

    def __init__(self, channels: int, n_freq: int, gru_hidden: int = 128, gru_layers: int = 2):
        super().__init__()
        self.n_freq = int(n_freq)
        self.pooled_f = math.ceil(n_freq / 2)
        self.channels = int(channels)
        self.down = nn.Sequential(
            nn.Conv2d(channels, 8, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=8 * self.pooled_f,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.out_dim = gru_hidden * 2
        self.proj = nn.Sequential(
            nn.Linear(self.out_dim, channels * self.pooled_f),
            nn.ReLU(inplace=True),
        )
        self.up = FreqPixelShuffleUp(channels, channels, target_f=n_freq)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, C, F_len, T = x.shape
        d = self.down(x)
        seq = d.permute(0, 3, 1, 2).reshape(B, T, -1)
        gout = self.gru(seq)[0]
        g2d = self.proj(gout).reshape(B, T, C, self.pooled_f).permute(0, 2, 3, 1)
        return F.relu(x + self.up(g2d)), gout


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

    arch: str = "tcn"
    channels: int = 24
    pyramid_channels: Tuple[int, int, int] = (16, 24, 32)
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
    sym_split_bigru: bool = False
    bigru_hidden: int = 96
    gru_layers: int = 1
    gru_down_ch: int = 8
    post_octave_block: bool = False
    gru_conf_dim: int = 0
    conf_gru_hidden: int = 0
    use_rel_rms: bool = False
    gain_invariant_conf: bool = False
    use_local_rms: bool = False
    local_offline_rms: bool = False
    bounded_horizon: bool = False
    gru_clip: float = 0.0
    minimal_conf: bool = False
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
        for k in ("windows", "phase_windows", "harmonics", "phase_harmonics", "pyramid_channels"):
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

        stem_ch = c.pyramid_channels[0] if c.arch == "pyramid" else c.channels
        self.stem = nn.Sequential(
            nn.Conv2d(self.frontend.out_channels, stem_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                stem_ch,
                stem_ch,
                kernel_size=(5, 1),
                padding=(2, 0),
                groups=stem_ch,
                bias=False,
            ),
            TemporalConv2d(
                stem_ch,
                kernel_t=3,
                dilation_t=1,
                groups=stem_ch,
                causal=c.causal,
                future_taps=0,
            ),
            nn.BatchNorm2d(stem_ch),
            nn.ReLU(inplace=True),
        )

        self.gru_conf = None
        self.post_oct_block = None
        self.post_block = None
        if c.arch == "clean_v2":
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
            if c.sym_split_bigru:
                self.bigru = SymSplitBiGRU(
                    channels=c.channels,
                    n_freq=self.frontend.out_freq_bins,
                    gru_hidden=c.bigru_hidden,
                    gru_layers=c.gru_layers,
                    pool_stride=4,
                    down_channels=c.gru_down_ch,
                )
            else:
                self.bigru = CleanBiGRU(
                    channels=c.channels,
                    n_freq=self.frontend.out_freq_bins,
                    gru_hidden=c.bigru_hidden,
                    gru_layers=c.gru_layers,
                    pool_stride=4,
                    down_channels=c.gru_down_ch,
                    causal=c.causal,
                    gru_clip=c.gru_clip,
                )
            if c.post_octave_block:
                self.post_oct_block = HarmoTemporalBlock(
                    channels=c.channels,
                    freq_kernel=5,
                    freq_dilation=c.bpo,
                    time_kernel=3,
                    time_dilation=1,
                    causal=c.causal,
                    time_sym=not c.causal,
                )
            self.post_block = HarmoTemporalBlock(
                channels=c.channels,
                freq_kernel=5,
                freq_dilation=1,
                time_kernel=3,
                time_dilation=1,
                causal=c.causal,
                time_sym=not c.causal,
            )
            if c.gru_conf_dim > 0:
                self.gru_conf = nn.Linear(self.bigru.out_dim, c.gru_conf_dim)
            out_ch = c.channels
        elif c.arch == "pyramid":
            c0, c1, c2 = (int(x) for x in c.pyramid_channels)
            f0 = self.frontend.out_freq_bins
            f1 = math.ceil(f0 / 2)
            f2 = math.ceil(f1 / 2)
            self.enc0 = nn.ModuleList([
                HarmoTemporalBlock(c0, freq_kernel=5, freq_dilation=c.bpo, time_kernel=3, time_dilation=1, causal=c.causal, time_sym=not c.causal),
            ])
            self.down1 = nn.Sequential(
                nn.Conv2d(c0, c1, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0), bias=False),
                nn.BatchNorm2d(c1),
                nn.ReLU(inplace=True),
            )
            self.enc1 = nn.ModuleList([
                HarmoTemporalBlock(c1, freq_kernel=7, freq_dilation=1, time_kernel=5, time_dilation=2, causal=c.causal, time_sym=not c.causal),
                HarmoTemporalBlock(c1, freq_kernel=5, freq_dilation=max(1, c.bpo // 2), time_kernel=5, time_dilation=4, causal=c.causal, time_sym=not c.causal),
            ])
            self.down2 = nn.Sequential(
                nn.Conv2d(c1, c2, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0), bias=False),
                nn.BatchNorm2d(c2),
                nn.ReLU(inplace=True),
            )
            self.enc2 = nn.ModuleList([
                HarmoTemporalBlock(c2, freq_kernel=7, freq_dilation=1, time_kernel=5, time_dilation=4, causal=c.causal, time_sym=not c.causal),
                HarmoTemporalBlock(c2, freq_kernel=5, freq_dilation=max(1, c.bpo // 4), time_kernel=5, time_dilation=8, causal=c.causal, time_sym=not c.causal),
            ])
            self.bigru = PyramidBiGRU(c2, n_freq=f2, gru_hidden=c.bigru_hidden, gru_layers=c.gru_layers)
            self.up1 = FreqPixelShuffleUp(c2, c1, target_f=f1)
            self.dec1 = HarmoTemporalBlock(c1, freq_kernel=5, freq_dilation=1, time_kernel=5, time_dilation=2, causal=c.causal, time_sym=not c.causal)
            self.up0 = FreqPixelShuffleUp(c1, c0, target_f=f0)
            self.dec0 = HarmoTemporalBlock(c0, freq_kernel=5, freq_dilation=1, time_kernel=3, time_dilation=1, causal=c.causal, time_sym=not c.causal)
            self.blocks = nn.ModuleList()
            if c.gru_conf_dim > 0:
                self.gru_conf = nn.Linear(self.bigru.out_dim, c.gru_conf_dim)
            out_ch = c0
        else:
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
            out_ch = c.channels

        self.proj = nn.Sequential(
            nn.Conv2d(out_ch, c.proj_channels, kernel_size=1, bias=False),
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
        if c.minimal_conf:
            # Minimal gain-invariant confidence inputs: ch_att (proj_ch) + neg_ent (1) + 3 rel_rms + gru_conf
            conf_in = c.proj_channels + 1 + 3 + (c.gru_conf_dim if self.gru_conf is not None else 0)
        elif c.use_rich_conf:
            if c.gain_invariant_conf:
                # flatness (len(w)) + 2 band ratios (lo-mid, hi-mid) + phase_coh (2*len(pw)) + 2 rel_rms (+1 local)
                aux_dim = len(c.windows) + 2 + 2 * len(c.phase_windows) + 2 + (1 if (c.use_local_rms and not c.causal) else 0)
            else:
                aux_dim = self.frontend.aux_cue_channels + (2 if c.use_rel_rms else 0)
            conf_in = (
                2 * c.proj_channels
                + 4
                + aux_dim
                + (c.gru_conf_dim if self.gru_conf is not None else 0)
            )
        else:
            conf_in = c.proj_channels + len(c.windows)

        if c.conf_gru_hidden > 0:
            self.conf_head = None
            self.conf_gru = nn.GRU(
                input_size=conf_in,
                hidden_size=c.conf_gru_hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=not c.causal,
            )
            cg_out = c.conf_gru_hidden * (1 if c.causal else 2)
            self.correctness_out = nn.Conv1d(cg_out, 1, kernel_size=1)
            self.voicing_out = nn.Conv1d(cg_out, 1, kernel_size=1)
        else:
            self.conf_gru = None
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
        self,
        feats: torch.Tensor,
        aux_cues: torch.Tensor,
        *,
        h0_bigru: Optional[torch.Tensor] = None,
        h0_conf: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        collect_z: bool = False,
    ):
        gout = None
        hn_bigru = None
        hn_conf = None
        az_list: List[torch.Tensor] = []
        if self.cfg.arch == "clean_v2":
            h = self.stem(feats)
            for blk in self.blocks:
                h = blk(h)
            if isinstance(self.bigru, CleanBiGRU) and (return_aux or collect_z):
                h, gout, hn_bigru, az_bigru = self.bigru(
                    h, h0=h0_bigru, return_state=True, collect_z=collect_z
                )
                az_list.extend(az_bigru)
            elif isinstance(self.bigru, CleanBiGRU) and h0_bigru is not None:
                h, gout = self.bigru(h, h0=h0_bigru)
            else:
                h, gout = self.bigru(h)
            if self.post_oct_block is not None:
                h = self.post_oct_block(h)
            h = self.post_block(h)
        elif self.cfg.arch == "pyramid":
            s0 = self.stem(feats)
            for blk in self.enc0:
                s0 = blk(s0)
            s1 = self.down1(s0)
            for blk in self.enc1:
                s1 = blk(s1)
            s2 = self.down2(s1)
            for blk in self.enc2:
                s2 = blk(s2)
            b2, gout = self.bigru(s2)
            d1 = self.dec1(F.relu(s1 + self.up1(b2)))
            h = self.dec0(F.relu(s0 + self.up0(d1)))
        else:
            h = self.stem(feats)
            for blk in self.blocks:
                h = blk(h)
            if self.bigru is not None:
                h = self.bigru(h)

        h = self.proj(h)[:, :, : self.n_pitch, :]
        z_map = self.pitch_head(h).squeeze(1)

        ch = self.conf_freq_conv(h)
        ch_max = ch.amax(dim=2)

        if self.cfg.minimal_conf:
            z_f32 = z_map.float()
            log_p = F.log_softmax(z_f32, dim=1)
            p = log_p.exp()
            ch_att = (ch.float() * p.unsqueeze(1)).sum(dim=2).to(ch_max.dtype)
            neg_ent = (p * log_p).sum(dim=1, keepdim=True).to(ch_max.dtype)
            nw = len(self.cfg.windows)
            rms = aux_cues[:, nw - 1 : nw, :].float()
            if self.cfg.causal:
                rel_mean = (rms - F.avg_pool1d(F.pad(rms, (31, 0), mode="replicate"), 32, stride=1)).to(ch_max.dtype)
                rel_max = (rms - F.max_pool1d(F.pad(rms, (127, 0), mode="replicate"), 128, stride=1)).to(ch_max.dtype)
                rel_local = (rms - F.avg_pool1d(F.pad(rms, (127, 0), mode="replicate"), 128, stride=1)).to(ch_max.dtype)
            elif self.cfg.local_offline_rms:
                rel_mean = (rms - F.avg_pool1d(F.pad(rms, (200, 200), mode="replicate"), 401, stride=1)).to(ch_max.dtype)
                rel_max = (rms - F.max_pool1d(F.pad(rms, (400, 400), mode="replicate"), 801, stride=1)).to(ch_max.dtype)
                rel_local = (rms - F.avg_pool1d(F.pad(rms, (50, 50), mode="replicate"), 101, stride=1)).to(ch_max.dtype)
            else:
                rel_mean = (rms - rms.mean(dim=-1, keepdim=True)).to(ch_max.dtype)
                rel_max = (rms - rms.amax(dim=-1, keepdim=True)).to(ch_max.dtype)
                rel_local = (rms - F.avg_pool1d(F.pad(rms, (50, 50), mode="replicate"), 101, stride=1)).to(ch_max.dtype)
            parts = [ch_att, neg_ent, rel_mean, rel_max, rel_local]
            if self.gru_conf is not None and gout is not None:
                parts.append(F.relu(self.gru_conf(gout)).transpose(1, 2).to(ch_max.dtype))
            c_in = torch.cat(parts, dim=1)
        elif self.cfg.use_rich_conf:
            z_f32 = z_map.float()
            log_p = F.log_softmax(z_f32, dim=1)
            p = log_p.exp()
            ch_att = (ch.float() * p.unsqueeze(1)).sum(dim=2)
            neg_ent = (p * log_p).sum(dim=1, keepdim=True)
            z_margin = (z_f32.amax(dim=1, keepdim=True) - z_f32.mean(dim=1, keepdim=True)) * 0.1
            oct_comp = (p[:, : -self.bpo, :] * p[:, self.bpo :, :]).sum(dim=1, keepdim=True)
            fifth_comp = (p[:, : -self.d_fifth, :] * p[:, self.d_fifth :, :]).sum(dim=1, keepdim=True)
            parts = [
                ch_att.to(ch_max.dtype),
                ch_max,
                neg_ent.to(ch_max.dtype),
                z_margin.to(ch_max.dtype),
                oct_comp.to(ch_max.dtype),
                fifth_comp.to(ch_max.dtype),
            ]
            if self.cfg.gain_invariant_conf:
                nw = len(self.cfg.windows)
                rms = aux_cues[:, nw - 1 : nw, :].float()
                flat = aux_cues[:, nw : 2 * nw, :]
                band = aux_cues[:, 2 * nw : 2 * nw + 3, :]
                b_lo_mid = band[:, 0:1, :] - band[:, 1:2, :]
                b_hi_mid = band[:, 2:3, :] - band[:, 1:2, :]
                coh = aux_cues[:, 2 * nw + 3 :, :]
                if self.cfg.causal:
                    rel_mean = (rms - F.avg_pool1d(F.pad(rms, (31, 0), mode="replicate"), 32, stride=1)).to(ch_max.dtype)
                    rel_max = (rms - F.max_pool1d(F.pad(rms, (63, 0), mode="replicate"), 64, stride=1)).to(ch_max.dtype)
                    parts.extend([flat.to(ch_max.dtype), b_lo_mid.to(ch_max.dtype), b_hi_mid.to(ch_max.dtype), coh.to(ch_max.dtype), rel_mean, rel_max])
                else:
                    rel_mean = (rms - rms.mean(dim=-1, keepdim=True)).to(ch_max.dtype)
                    rel_max = (rms - rms.amax(dim=-1, keepdim=True)).to(ch_max.dtype)
                    parts.extend([flat.to(ch_max.dtype), b_lo_mid.to(ch_max.dtype), b_hi_mid.to(ch_max.dtype), coh.to(ch_max.dtype), rel_mean, rel_max])
                    if self.cfg.use_local_rms:
                        rel_local = (rms - F.avg_pool1d(F.pad(rms, (50, 50), mode="replicate"), 101, stride=1)).to(ch_max.dtype)
                        parts.append(rel_local)
            else:
                parts.append(aux_cues.to(ch_max.dtype))
                if self.cfg.use_rel_rms:
                    rms0 = aux_cues[:, :1, :].float()
                    rel_mean = (rms0 - rms0.mean(dim=-1, keepdim=True)).to(ch_max.dtype)
                    rel_max = (rms0 - rms0.amax(dim=-1, keepdim=True)).to(ch_max.dtype)
                    parts.extend([rel_mean, rel_max])
            if self.gru_conf is not None and gout is not None:
                parts.append(F.relu(self.gru_conf(gout)).transpose(1, 2).to(ch_max.dtype))
            c_in = torch.cat(parts, dim=1)
        else:
            c_in = torch.cat([ch_max, aux_cues[:, : len(self.cfg.windows), :].to(ch_max.dtype)], dim=1)

        if self.conf_gru is not None:
            if h0_conf is not None or return_aux or collect_z or self.cfg.gru_clip > 0.0:
                cf_seq, hn_conf, az_conf = run_gru_with_gates(
                    self.conf_gru,
                    c_in.transpose(1, 2),
                    h0=h0_conf,
                    collect_z=collect_z,
                    clip=self.cfg.gru_clip,
                )
                az_list.extend(az_conf)
            else:
                cf_seq = self.conf_gru(c_in.transpose(1, 2))[0]
            cf = cf_seq.transpose(1, 2)
        else:
            cf = self.conf_head(c_in)
        corr_logit = self.correctness_out(cf).squeeze(1)
        voic_logit = self.voicing_out(cf).squeeze(1)
        if return_aux:
            aux_out: Dict[str, object] = {
                "hn_bigru": hn_bigru,
                "hn_conf": hn_conf,
                "az_list": az_list,
            }
            return z_map.transpose(1, 2), corr_logit, voic_logit, aux_out
        return z_map.transpose(1, 2), corr_logit, voic_logit

    def forward(
        self,
        audio: torch.Tensor,
        *,
        h0_bigru: Optional[torch.Tensor] = None,
        h0_conf: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        collect_z: bool = False,
    ):
        feats, aux_cues = self.frontend(audio)
        return self.forward_features(
            feats,
            aux_cues,
            h0_bigru=h0_bigru,
            h0_conf=h0_conf,
            return_aux=return_aux,
            collect_z=collect_z,
        )

    def receptive_field_frames(self) -> Tuple[int, int]:
        """Convolutional context through the confidence head, excluding STFT and GRU."""
        left = 2 if self.cfg.causal else 1
        right = 0 if self.cfg.causal else 1
        if self.cfg.arch == "pyramid":
            pyramid_blocks = (*self.enc0, *self.enc1, *self.enc2, self.dec1, self.dec0)
            for blk in pyramid_blocks:
                span = blk.dw_time.span
                left += span if self.cfg.causal else span // 2
                right += 0 if self.cfg.causal else span // 2
        else:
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
            if self.post_oct_block is not None:
                span = self.post_oct_block.dw_time.span
                left += span if self.cfg.causal else span // 2
                right += 0 if self.cfg.causal else span // 2
            if self.post_block is not None:
                span = self.post_block.dw_time.span
                left += span if self.cfg.causal else span // 2
                right += 0 if self.cfg.causal else span // 2
        if self.conf_head is not None:
            for layer in self.conf_head:
                if isinstance(layer, TemporalConv1d):
                    left += layer.span if self.cfg.causal else layer.span // 2
                    right += 0 if self.cfg.causal else layer.span // 2
        if self.cfg.causal and (self.cfg.minimal_conf or self.cfg.gain_invariant_conf):
            # Account for causal peak-RMS window (128 frames for minimal_conf, 64 for gain_invariant_conf) + conf_head RF
            rms_left = 127 if self.cfg.minimal_conf else 63
            conf_left = 0
            if self.conf_head is not None:
                for layer in self.conf_head:
                    if isinstance(layer, TemporalConv1d):
                        conf_left += layer.span
            left = max(left, rms_left + conf_left)
        elif not self.cfg.causal and self.cfg.local_offline_rms:
            left = max(left, 400)
            right = max(right, 400)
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
