"""Fused self-contained ONNX exporter for HSPE (Harmonic-Spectral Pitch Estimation) (zero-Gather STFT + NCHWc-ReLU)."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

from .features import COH_EPS, SPEC_LOG_FLOOR, HSPEFrontend
from .model import (
    CleanBiGRU,
    FreqPixelShuffleUp,
    FrequencySubsampleBiGRU,
    HSPEConfig,
    HSPENet,
    HarmoTemporalBlock,
    PyramidBiGRU,
    SymSplitBiGRU,
    TemporalConv1d,
    TemporalConv2d,
    TimeSymConv1d,
    TimeSymConv2d,
    decode_pitch_hz,
    expand_time_symmetry,
    recurrent_context,
)

# 2-stage Cooley-Tukey factorizations N = R * C
CT_SPLITS = {
    256: (16, 16),
    320: (20, 16),
    480: (24, 20),
    512: (32, 16),
    640: (32, 20),
    960: (32, 30),
    1024: (32, 32),
    1920: (48, 40),
    2048: (64, 32),
}


class FactoredSTFT(nn.Module):
    """Exact 2-stage Cooley-Tukey real-to-complex STFT.

    When n_fft is an integer multiple of hop_size (e.g. 480=3*160, 960=6*160, 1920=12*160),
    uses zero-Gather block Reshape + Concat slicing -> dramatically faster on CPU!
    """

    def __init__(self, n_fft: int, hop_size: int, window: torch.Tensor):
        super().__init__()
        if n_fft not in CT_SPLITS:
            raise ValueError(f"Unsupported n_fft={n_fft}; add to CT_SPLITS")
        R, C = CT_SPLITS[n_fft]
        self.n_fft = n_fft
        self.hop_size = hop_size
        self.R = R
        self.C = C
        self.n_lin = n_fft // 2 + 1
        self.exact_hop_mult = (n_fft % hop_size == 0) and ((n_fft // 2) % hop_size == 0 or n_fft % hop_size == 0)
        self.n_hops_in_win = n_fft // hop_size if n_fft % hop_size == 0 else 0

        win_cr = window.double().numpy().reshape(C, R)
        self.register_buffer("win_cr", torch.tensor(win_cr, dtype=torch.float32), persistent=True)

        c_idx = np.arange(C, dtype=np.float64)
        p_idx = np.arange(C, dtype=np.float64)
        ang1 = -2.0 * math.pi * np.outer(p_idx, c_idx) / C
        self.register_buffer("w1_re", torch.tensor(np.cos(ang1), dtype=torch.float32), persistent=True)
        self.register_buffer("w1_im", torch.tensor(np.sin(ang1), dtype=torch.float32), persistent=True)

        r_idx = np.arange(R, dtype=np.float64)
        ang_tw = -2.0 * math.pi * np.outer(p_idx, r_idx) / n_fft
        self.register_buffer("tw_re", torch.tensor(np.cos(ang_tw), dtype=torch.float32), persistent=True)
        self.register_buffer("tw_im", torch.tensor(np.sin(ang_tw), dtype=torch.float32), persistent=True)

        q_idx = np.arange(R, dtype=np.float64)
        ang2 = -2.0 * math.pi * np.outer(r_idx, q_idx) / R
        n_q = R // 2 + 1
        self.n_q = n_q
        self.register_buffer("w2_re", torch.tensor(np.cos(ang2[:, :n_q]), dtype=torch.float32), persistent=True)
        self.register_buffer("w2_im", torch.tensor(np.sin(ang2[:, :n_q]), dtype=torch.float32), persistent=True)

        if not self.exact_hop_mult:
            self.register_buffer("win_offsets", torch.arange(n_fft, dtype=torch.int64), persistent=True)

    def forward(self, audio: torch.Tensor, n_frames) -> Tuple[torch.Tensor, torch.Tensor]:
        pad = self.n_fft // 2
        if self.exact_hop_mult:
            # Zero-Gather fast path!
            # Slice audio to exact usable length n_frames * hop + extra right samples up to pad
            # Pad left by `pad` and right so total length >= (n_frames - 1) * hop + n_fft
            # Note: since pad = n_fft//2, for odd M=3 (480=3*160), pad=240 = 1.5*160!
            # Shift blocks by half-hop if pad % hop != 0:
            # Pad left by `pad` and right by `pad`, then truncate to exact (n_frames + M - 1) * hop!
            M = self.n_hops_in_win
            need = (n_frames + M - 1) * self.hop_size
            x = F.pad(audio, (pad, pad)).narrow(1, 0, need)
            blocks = x.reshape(n_frames + M - 1, self.hop_size)
            frames = torch.cat([blocks.narrow(0, k, n_frames) for k in range(M)], dim=1)
            frames = frames.reshape(n_frames, self.C, self.R) * self.win_cr[None, :, :]
        else:
            x = F.pad(audio, (pad, pad))
            starts = torch.arange(0, n_frames, device=audio.device, dtype=torch.int64) * self.hop_size
            idx = starts[:, None] + self.win_offsets[None, :]
            frames = x[0].index_select(0, idx.reshape(-1)).reshape(-1, self.C, self.R) * self.win_cr[None, :, :]

        s1_re = torch.matmul(self.w1_re, frames)
        s1_im = torch.matmul(self.w1_im, frames)

        t_re = s1_re * self.tw_re[None] - s1_im * self.tw_im[None]
        t_im = s1_re * self.tw_im[None] + s1_im * self.tw_re[None]

        o_re = torch.matmul(t_re, self.w2_re) - torch.matmul(t_im, self.w2_im)
        o_im = torch.matmul(t_re, self.w2_im) + torch.matmul(t_im, self.w2_re)

        out_re = o_re.transpose(1, 2).reshape(-1, self.n_q * self.C)[:, : self.n_lin].transpose(0, 1).unsqueeze(0)
        out_im = o_im.transpose(1, 2).reshape(-1, self.n_q * self.C)[:, : self.n_lin].transpose(0, 1).unsqueeze(0)
        return out_re, out_im


def _plain_conv(mod: nn.Module) -> nn.Module:
    if isinstance(mod, TimeSymConv2d):
        w = expand_time_symmetry(mod.weight).detach().clone()
        conv = nn.Conv2d(
            w.shape[1] * mod.groups,
            w.shape[0],
            kernel_size=w.shape[2:],
            stride=mod.stride,
            padding=mod.padding,
            dilation=mod.dilation,
            groups=mod.groups,
            bias=mod.bias is not None,
        )
        conv.weight = nn.Parameter(w)
        if mod.bias is not None:
            conv.bias = nn.Parameter(mod.bias.detach().clone())
        return conv.eval()
    if isinstance(mod, TimeSymConv1d):
        w = expand_time_symmetry(mod.weight).detach().clone()
        conv = nn.Conv1d(
            w.shape[1] * mod.groups,
            w.shape[0],
            kernel_size=w.shape[2:],
            stride=mod.stride,
            padding=mod.padding,
            dilation=mod.dilation,
            groups=mod.groups,
            bias=mod.bias is not None,
        )
        conv.weight = nn.Parameter(w)
        if mod.bias is not None:
            conv.bias = nn.Parameter(mod.bias.detach().clone())
        return conv.eval()
    return copy.deepcopy(mod).eval()


class ExportTemporalConv2d(nn.Module):
    def __init__(self, src: TemporalConv2d, bn: nn.BatchNorm2d | None = None):
        super().__init__()
        self.causal = src.causal
        self.pad_left = src.pad_left
        self.pad_right = src.pad_right
        conv = _plain_conv(src.conv)
        self.conv = fuse_conv_bn_eval(conv, bn) if bn is not None else conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal and (self.pad_left > 0 or self.pad_right > 0):
            x = F.pad(x, (self.pad_left, self.pad_right, 0, 0))
        return self.conv(x)


class ExportTemporalConv1d(nn.Module):
    def __init__(self, src: TemporalConv1d, bn: nn.BatchNorm1d | None = None):
        super().__init__()
        self.causal = src.causal
        self.pad_left = src.pad_left
        self.pad_right = src.pad_right
        conv = _plain_conv(src.conv)
        self.conv = fuse_conv_bn_eval(conv, bn) if bn is not None else conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal and (self.pad_left > 0 or self.pad_right > 0):
            x = F.pad(x, (self.pad_left, self.pad_right))
        return self.conv(x)


class ExportHarmoBlock(nn.Module):
    def __init__(self, src: HarmoTemporalBlock):
        super().__init__()
        self.dw_freq = _plain_conv(src.dw_freq)
        self.dw_time = ExportTemporalConv2d(src.dw_time, src.bn1)
        self.pw = fuse_conv_bn_eval(_plain_conv(src.pw), src.bn2)
        self.use_film = src.use_film
        if src.use_film:
            self.film_net = nn.Sequential(
                ExportTemporalConv1d(src.film_net[0]),
                nn.ReLU(),
                copy.deepcopy(src.film_net[2]).eval(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.dw_time(self.dw_freq(x)))
        h = self.pw(h)
        if self.use_film:
            ctx = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
            gb = self.film_net(ctx)
            gamma, beta = gb.chunk(2, dim=1)
            h = h * (1.0 + 0.5 * torch.tanh(gamma[:, :, None, :])) + beta[:, :, None, :]
        return F.relu(x + h)


class ExportBiGRU(nn.Module):
    def __init__(self, src: FrequencySubsampleBiGRU):
        super().__init__()
        self.down = nn.Sequential(fuse_conv_bn_eval(_plain_conv(src.down[0]), src.down[1]), nn.ReLU())
        self.gru = copy.deepcopy(src.gru).eval()
        self.symmetric = src.symmetric
        self.proj = copy.deepcopy(src.proj).eval()
        self.bn = copy.deepcopy(src.bn).eval()
        self.channels = src.channels
        self.pooled_f = src.pooled_f

    def forward(self, x: torch.Tensor, history=None):
        B, C, F_len, T = x.shape
        d = self.down(x)
        seq = d.permute(0, 3, 1, 2).reshape(B, T, -1)
        if history is None:
            out = recurrent_context(self.gru, seq, self.symmetric)
        else:
            # One forward GRU layer. Reuse committed outputs for the overlapping
            # convolution context, and resume at the last committed hidden state.
            initial = torch.cat((seq.new_zeros((1, 1, self.gru.hidden_size)), history), dim=1)
            fresh, _ = self.gru(seq[:, history.shape[1]:], initial[:, -1:])
            out = torch.cat((history, fresh), dim=1)
        states = out
        out = self.proj(out).reshape(B, T, self.channels, self.pooled_f).permute(0, 2, 3, 1)
        up = F.interpolate(out, size=(F_len, T), mode="bilinear", align_corners=False)
        return F.relu(x + self.bn(up)), states


class ExportCleanBiGRU(nn.Module):
    def __init__(self, src: CleanBiGRU):
        super().__init__()
        self.down = nn.Sequential(fuse_conv_bn_eval(_plain_conv(src.down[0]), src.down[1]), nn.ReLU())
        self.gru = copy.deepcopy(src.gru).eval()
        self.proj = copy.deepcopy(src.proj).eval()
        self.up_conv = fuse_conv_bn_eval(_plain_conv(src.up_conv), src.up_bn)
        self.channels = src.channels
        self.pool_stride = src.pool_stride
        self.pooled_f = src.pooled_f

    def forward(self, x: torch.Tensor, history=None):
        B, C, F_len, T = x.shape
        d = self.down(x)
        seq = d.permute(0, 3, 1, 2).reshape(B, T, -1)
        if history is None:
            gout = self.gru(seq)[0]
        else:
            initial = torch.cat((seq.new_zeros((1, 1, self.gru.hidden_size)), history), dim=1)
            fresh, _ = self.gru(seq[:, history.shape[1]:], initial[:, -1:])
            gout = torch.cat((history, fresh), dim=1)
        g2d = self.proj(gout).reshape(B, T, C, self.pooled_f).permute(0, 2, 3, 1)
        y = self.up_conv(g2d)
        up = (
            y.reshape(B, C, self.pool_stride, self.pooled_f, T)
            .permute(0, 1, 3, 2, 4)
            .reshape(B, C, self.pooled_f * self.pool_stride, T)[:, :, :F_len, :]
        )
        return F.relu(x + up), gout


class ExportSymSplitBiGRU(nn.Module):
    """Exports weight-tied SymSplitBiGRU using native ONNX bidirectional GRU nodes (zero Flip ops)."""

    def __init__(self, src: SymSplitBiGRU):
        super().__init__()
        self.down = nn.Sequential(fuse_conv_bn_eval(_plain_conv(src.down[0]), src.down[1]), nn.ReLU())
        bi_grus = []
        for g in src.grus:
            bi = nn.GRU(
                input_size=g.input_size,
                hidden_size=g.hidden_size,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            ).eval()
            with torch.no_grad():
                for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
                    val = getattr(g, name).detach().clone()
                    getattr(bi, name).copy_(val)
                    getattr(bi, f"{name}_reverse").copy_(val)
            bi_grus.append(bi)
        self.bi_grus = nn.ModuleList(bi_grus)
        self.proj = copy.deepcopy(src.proj).eval()
        self.up_conv = fuse_conv_bn_eval(_plain_conv(src.up_conv), src.up_bn)
        self.channels = src.channels
        self.pool_stride = src.pool_stride
        self.pooled_f = src.pooled_f

    def forward(self, x: torch.Tensor, history=None):
        B, C, F_len, T = x.shape
        d = self.down(x)
        h = d.permute(0, 3, 1, 2).reshape(B, T, -1)
        gout = None
        for i, bi in enumerate(self.bi_grus):
            out = bi(h)[0]
            fwd, bwd = out.chunk(2, dim=-1)
            h = 0.5 * (fwd + bwd)
            if i == len(self.bi_grus) - 1:
                gout = out
        g2d = self.proj(h).reshape(B, T, C, self.pooled_f).permute(0, 2, 3, 1)
        y = self.up_conv(g2d)
        up = (
            y.reshape(B, C, self.pool_stride, self.pooled_f, T)
            .permute(0, 1, 3, 2, 4)
            .reshape(B, C, self.pooled_f * self.pool_stride, T)[:, :, :F_len, :]
        )
        return F.relu(x + up), gout


class ExportFreqPixelShuffleUp(nn.Module):
    def __init__(self, src: FreqPixelShuffleUp):
        super().__init__()
        self.conv = fuse_conv_bn_eval(_plain_conv(src.conv), src.bn)
        self.out_ch = src.out_ch
        self.target_f = src.target_f

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        B, _, F_len, T = y.shape
        y = y.reshape(B, self.out_ch, 2, F_len, T).permute(0, 1, 3, 2, 4).reshape(B, self.out_ch, F_len * 2, T)
        return y[:, :, : self.target_f, :]


class ExportPyramidBiGRU(nn.Module):
    def __init__(self, src: PyramidBiGRU):
        super().__init__()
        self.down = nn.Sequential(fuse_conv_bn_eval(_plain_conv(src.down[0]), src.down[1]), nn.ReLU())
        self.gru = copy.deepcopy(src.gru).eval()
        self.proj = copy.deepcopy(src.proj).eval()
        self.up = ExportFreqPixelShuffleUp(src.up)
        self.channels = src.channels
        self.pooled_f = src.pooled_f

    def forward(self, x: torch.Tensor):
        B, C, F_len, T = x.shape
        d = self.down(x)
        seq = d.permute(0, 3, 1, 2).reshape(B, T, -1)
        gout = self.gru(seq)[0]
        g2d = self.proj(gout).reshape(B, T, C, self.pooled_f).permute(0, 2, 3, 1)
        return F.relu(x + self.up(g2d)), gout


class ExportHSPEONNX(nn.Module):
    """Complete self-contained float32 audio -> (pitch_hz, confidence) graph for ONNX export."""

    def __init__(self, source: HSPENet):
        super().__init__()
        source.eval()
        self.cfg = source.cfg
        fe: HSPEFrontend = source.frontend
        self.hop_size = fe.hop_size
        self.windows = fe.windows
        self.phase_windows = fe.phase_windows
        self.causal = fe.causal
        self.use_harmonic_stack = fe.use_harmonic_stack
        self.n_pitch = fe.n_pitch
        self.bpo = source.bpo
        self.d_fifth = source.d_fifth

        self.stfts = nn.ModuleList()
        for i, w in enumerate(fe.windows):
            win = getattr(fe, f"window_{i}")
            self.stfts.append(FactoredSTFT(w, fe.hop_size, win))
            self.register_buffer(f"lin2log_{i}", getattr(fe, f"lin2log_{i}").clone())
            if w in fe.phase_windows:
                self.register_buffer(f"rot_cos_{i}", getattr(fe, f"rot_cos_{i}").clone())
                self.register_buffer(f"rot_sin_{i}", getattr(fe, f"rot_sin_{i}").clone())

        self.register_buffer("band_pool", fe.band_pool.clone())
        self.register_buffer("pitch_bin_centers", fe.pitch_bin_centers.clone())
        self.register_buffer("log_pitch_centers", fe.log_pitch_centers.float().clone())

        if self.use_harmonic_stack:
            self.h_pad_lo = fe.h_pad_lo
            self.h_pad_hi = fe.h_pad_hi
            self.h_starts = fe.h_starts
            if fe.phase_windows and fe.phase_harmonics:
                self.ph_pad_lo = fe.ph_pad_lo
                self.ph_pad_hi = fe.ph_pad_hi
                self.ph_starts = fe.ph_starts

        self.stem_pw = fuse_conv_bn_eval(_plain_conv(source.stem[0]), source.stem[1])
        self.stem_dwf = _plain_conv(source.stem[3])
        self.stem_dwt = ExportTemporalConv2d(source.stem[4], source.stem[5])

        self.arch = source.cfg.arch
        self.gru_conf = copy.deepcopy(source.gru_conf).eval() if getattr(source, "gru_conf", None) is not None else None
        self.post_oct_block = None
        self.post_block = None
        if self.arch == "clean_v2":
            self.blocks = nn.ModuleList([ExportHarmoBlock(b) for b in source.blocks])
            self.bigru = (
                ExportSymSplitBiGRU(source.bigru)
                if isinstance(source.bigru, SymSplitBiGRU)
                else ExportCleanBiGRU(source.bigru)
            )
            if getattr(source, "post_oct_block", None) is not None:
                self.post_oct_block = ExportHarmoBlock(source.post_oct_block)
            self.post_block = ExportHarmoBlock(source.post_block)
        elif self.arch == "pyramid":
            self.enc0 = nn.ModuleList([ExportHarmoBlock(b) for b in source.enc0])
            self.down1 = nn.Sequential(fuse_conv_bn_eval(_plain_conv(source.down1[0]), source.down1[1]), nn.ReLU())
            self.enc1 = nn.ModuleList([ExportHarmoBlock(b) for b in source.enc1])
            self.down2 = nn.Sequential(fuse_conv_bn_eval(_plain_conv(source.down2[0]), source.down2[1]), nn.ReLU())
            self.enc2 = nn.ModuleList([ExportHarmoBlock(b) for b in source.enc2])
            self.bigru = ExportPyramidBiGRU(source.bigru)
            self.up1 = ExportFreqPixelShuffleUp(source.up1)
            self.dec1 = ExportHarmoBlock(source.dec1)
            self.up0 = ExportFreqPixelShuffleUp(source.up0)
            self.dec0 = ExportHarmoBlock(source.dec0)
            self.blocks = nn.ModuleList()
        else:
            self.blocks = nn.ModuleList([ExportHarmoBlock(b) for b in source.blocks])
            self.bigru = ExportBiGRU(source.bigru) if source.bigru is not None else None

        self.proj_pw = fuse_conv_bn_eval(_plain_conv(source.proj[0]), source.proj[1])
        self.proj_dw = fuse_conv_bn_eval(_plain_conv(source.proj[3]), source.proj[4])

        self.pitch_head = copy.deepcopy(source.pitch_head).eval()
        self.conf_freq_conv = copy.deepcopy(source.conf_freq_conv).eval()

        if getattr(source, "conf_gru", None) is not None:
            self.conf_gru = copy.deepcopy(source.conf_gru).eval()
            self.conf1 = self.conf2 = self.conf3 = None
        else:
            self.conf_gru = None
            ch = source.conf_head
            self.conf1 = ExportTemporalConv1d(ch[0], ch[1])
            self.conf2 = ExportTemporalConv1d(ch[3], ch[4])
            self.conf3 = ExportTemporalConv1d(ch[6], ch[7])
        self.correctness_out = copy.deepcopy(source.correctness_out).eval()

    def _phase_coh(self, re, im, mag, rot_cos, rot_sin, fb, warped):
        r0 = torch.cat([re[..., :1], re[..., :-1]], dim=-1)
        m0 = torch.cat([im[..., :1], im[..., :-1]], dim=-1)
        mag0 = torch.cat([mag[..., :1], mag[..., :-1]], dim=-1)
        cross_re = r0 * re + m0 * im
        cross_im = r0 * im - m0 * re
        max_mag = torch.maximum(mag0, mag)
        u_re = cross_re / (max_mag + COH_EPS)
        u_im = cross_im / (max_mag + COH_EPS)
        if self.causal:
            zero_col = torch.zeros_like(u_re[..., :1])
            c_re = torch.cat([zero_col, u_re[..., 1:]], dim=-1)
            c_im = torch.cat([zero_col, u_im[..., 1:]], dim=-1)
        else:
            step_re = u_re[..., 1:]
            step_im = u_im[..., 1:]
            left_re = torch.cat([step_re[..., :1], step_re], dim=-1)
            right_re = torch.cat([step_re, step_re[..., -1:]], dim=-1)
            left_im = torch.cat([step_im[..., :1], step_im], dim=-1)
            right_im = torch.cat([step_im, step_im[..., -1:]], dim=-1)
            c_re = 0.5 * (left_re + right_re)
            c_im = 0.5 * (left_im + right_im)
        denom = warped + COH_EPS
        w_re_raw = torch.matmul(fb, c_re) / denom
        w_im_raw = torch.matmul(fb, c_im) / denom
        rc = rot_cos[None, :, None]
        rs = rot_sin[None, :, None]
        w_re = w_re_raw * rc + w_im_raw * rs
        w_im = w_im_raw * rc - w_re_raw * rs
        return w_re.clamp(-1.0, 1.0), w_im.clamp(-1.0, 1.0)

    def _slice_harm(self, x, pad_lo: int, pad_hi: int, starts: Tuple[int, ...]):
        xp = F.pad(x, (0, 0, pad_lo, pad_hi), value=0.0)
        P = self.n_pitch
        return torch.cat([xp[:, :, s : s + P, :] for s in starts], dim=1)

    def forward(
        self, audio: torch.Tensor, fmin: torch.Tensor, fmax: torch.Tensor, history=None
    ):
        n_frames = audio.shape[-1] // self.hop_size
        norm_mags = []
        phase_feats = []
        aux_list = []
        flat_list = []
        coh_stats = []
        mid_log = None

        for i, w in enumerate(self.windows):
            re, im = self.stfts[i](audio, n_frames)
            mag = torch.sqrt(re * re + im * im + 1e-16)
            fb = getattr(self, f"lin2log_{i}")
            warped = torch.matmul(fb, mag)
            frame_rms = torch.sqrt((warped * warped).mean(dim=1, keepdim=True) + 1e-12)
            rel_mag = warped / (frame_rms + 1e-7)
            norm_mags.append(torch.log(rel_mag + 1e-4))
            aux_list.append(torch.log(frame_rms.squeeze(1) + SPEC_LOG_FLOOR))

            if not self.cfg.minimal_conf:
                log_w = torch.log(warped + SPEC_LOG_FLOOR)
                geom = torch.exp(log_w.mean(dim=1))
                arith = warped.mean(dim=1) + SPEC_LOG_FLOOR
                flat_list.append((geom / arith).clamp(0.0, 1.0))

                if w == 960 or w == 1024 or (mid_log is None and i == len(self.windows) - 1):
                    mid_log = log_w

            if w in self.phase_windows:
                coh_re, coh_im = self._phase_coh(
                    re, im, mag, getattr(self, f"rot_cos_{i}"), getattr(self, f"rot_sin_{i}"), fb, warped + frame_rms * 1e-4
                )
                phase_feats.extend([coh_re, coh_im])
                if not self.cfg.minimal_conf:
                    cm = torch.sqrt(coh_re * coh_re + coh_im * coh_im + 1e-12)
                    w_sum = warped.sum(dim=1) + SPEC_LOG_FLOOR
                    coh_stats.append((warped * cm).sum(dim=1) / w_sum)
                    coh_stats.append((warped * coh_re).sum(dim=1) / w_sum)

        if self.cfg.minimal_conf:
            aux_cues = torch.stack(aux_list, dim=1)
        else:
            band_e = torch.matmul(self.band_pool, mid_log)
            aux_cues = torch.cat(
                [
                    torch.stack(aux_list, dim=1),
                    torch.stack(flat_list, dim=1),
                    band_e,
                    *([] if not coh_stats else [torch.stack(coh_stats, dim=1)]),
                ],
                dim=1,
            )

        mag_stack = torch.stack(norm_mags, dim=1)
        if self.use_harmonic_stack:
            feats = self._slice_harm(mag_stack, self.h_pad_lo, self.h_pad_hi, self.h_starts)
            if phase_feats:
                ph_h = self._slice_harm(
                    torch.stack(phase_feats, dim=1), self.ph_pad_lo, self.ph_pad_hi, self.ph_starts
                )
                feats = torch.cat([feats, ph_h], dim=1)
        else:
            feats = torch.cat([mag_stack, torch.stack(phase_feats, dim=1)], dim=1) if phase_feats else mag_stack

        gout = None
        states = None
        if self.arch == "clean_v2":
            h = F.relu(self.stem_dwt(self.stem_dwf(F.relu(self.stem_pw(feats)))))
            for blk in self.blocks:
                h = blk(h)
            h, gout = self.bigru(h, history)
            states = gout
            if self.post_oct_block is not None:
                h = self.post_oct_block(h)
            h = self.post_block(h)
        elif self.arch == "pyramid":
            s0 = F.relu(self.stem_dwt(self.stem_dwf(F.relu(self.stem_pw(feats)))))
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
            h = F.relu(self.stem_dwt(self.stem_dwf(F.relu(self.stem_pw(feats)))))
            for blk in self.blocks:
                h = blk(h)
            if self.bigru is not None:
                h, states = self.bigru(h, history)

        h = F.relu(self.proj_dw(F.relu(self.proj_pw(h))))[:, :, : self.n_pitch, :]
        z_map = self.pitch_head(h).squeeze(1)

        ch = self.conf_freq_conv(h)
        if self.cfg.minimal_conf:
            log_p = F.log_softmax(z_map, dim=1)
            p = log_p.exp()
            ch_att = (ch * p.unsqueeze(1)).sum(dim=2)
            neg_ent = (p * log_p).sum(dim=1, keepdim=True)
            nw = len(self.windows)
            rms = aux_cues[:, nw - 1 : nw, :]
            if self.causal:
                rel_mean = rms - F.avg_pool1d(F.pad(rms, (31, 0), mode="replicate"), 32, stride=1)
                rel_max = rms - F.max_pool1d(F.pad(rms, (127, 0), mode="replicate"), 128, stride=1)
                rel_local = rms - F.avg_pool1d(F.pad(rms, (127, 0), mode="replicate"), 128, stride=1)
            elif self.cfg.local_offline_rms:
                rel_mean = rms - F.avg_pool1d(F.pad(rms, (200, 200), mode="replicate"), 401, stride=1)
                rel_max = rms - F.max_pool1d(F.pad(rms, (400, 400), mode="replicate"), 801, stride=1)
                rel_local = rms - F.avg_pool1d(F.pad(rms, (50, 50), mode="replicate"), 101, stride=1)
            else:
                rel_mean = rms - rms.mean(dim=-1, keepdim=True)
                rel_max = rms - rms.amax(dim=-1, keepdim=True)
                rel_local = rms - F.avg_pool1d(F.pad(rms, (50, 50), mode="replicate"), 101, stride=1)
            c_parts = [ch_att, neg_ent, rel_mean, rel_max, rel_local]
            if self.gru_conf is not None and gout is not None:
                c_parts.append(F.relu(self.gru_conf(gout)).transpose(1, 2))
            c_in = torch.cat(c_parts, dim=1)
        elif self.cfg.use_rich_conf:
            ch_max = ch.amax(dim=2)
            log_p = F.log_softmax(z_map, dim=1)
            p = log_p.exp()
            ch_att = (ch * p.unsqueeze(1)).sum(dim=2)
            neg_ent = (p * log_p).sum(dim=1, keepdim=True)
            z_margin = (z_map.amax(dim=1, keepdim=True) - z_map.mean(dim=1, keepdim=True)) * 0.1
            oct_comp = (p[:, : -self.bpo, :] * p[:, self.bpo :, :]).sum(dim=1, keepdim=True)
            fifth_comp = (p[:, : -self.d_fifth, :] * p[:, self.d_fifth :, :]).sum(dim=1, keepdim=True)
            c_parts = [ch_att, ch_max, neg_ent, z_margin, oct_comp, fifth_comp]
            if self.cfg.gain_invariant_conf:
                nw = len(self.windows)
                rms = aux_cues[:, nw - 1 : nw, :]
                flat = aux_cues[:, nw : 2 * nw, :]
                band = aux_cues[:, 2 * nw : 2 * nw + 3, :]
                b_lo_mid = band[:, 0:1, :] - band[:, 1:2, :]
                b_hi_mid = band[:, 2:3, :] - band[:, 1:2, :]
                coh = aux_cues[:, 2 * nw + 3 :, :]
                if self.cfg.causal:
                    rel_mean = rms - F.avg_pool1d(F.pad(rms, (31, 0), mode="replicate"), 32, stride=1)
                    rel_max = rms - F.max_pool1d(F.pad(rms, (63, 0), mode="replicate"), 64, stride=1)
                    c_parts.extend([flat, b_lo_mid, b_hi_mid, coh, rel_mean, rel_max])
                else:
                    c_parts.extend([flat, b_lo_mid, b_hi_mid, coh, rms - rms.mean(dim=-1, keepdim=True), rms - rms.amax(dim=-1, keepdim=True)])
                    if self.cfg.use_local_rms:
                        c_parts.append(rms - F.avg_pool1d(F.pad(rms, (50, 50), mode="replicate"), 101, stride=1))
            else:
                c_parts.append(aux_cues)
                if self.cfg.use_rel_rms:
                    rms0 = aux_cues[:, :1, :]
                    c_parts.append(rms0 - rms0.mean(dim=-1, keepdim=True))
                    c_parts.append(rms0 - rms0.amax(dim=-1, keepdim=True))
            if self.gru_conf is not None and gout is not None:
                c_parts.append(F.relu(self.gru_conf(gout)).transpose(1, 2))
            c_in = torch.cat(c_parts, dim=1)
        else:
            ch_max = ch.amax(dim=2)
            c_in = torch.cat([ch_max, aux_cues[:, : len(self.windows), :]], dim=1)

        if self.conf_gru is not None:
            cf = self.conf_gru(c_in.transpose(1, 2))[0].transpose(1, 2)
        else:
            cf = F.relu(self.conf3(F.relu(self.conf2(F.relu(self.conf1(c_in))))))
        conf = torch.sigmoid(self.correctness_out(cf).squeeze(1))

        logits = z_map.transpose(1, 2)
        inside = (self.pitch_bin_centers >= fmin) & (self.pitch_bin_centers <= fmax)
        best_all = logits.argmax(dim=-1)
        kept = inside[best_all]
        conf = torch.where(kept, conf, torch.zeros_like(conf))

        masked = logits.masked_fill(~inside[None, None, :], -1e9)
        W = self.cfg.decode_window
        off = torch.arange(-W, W + 1, device=logits.device, dtype=torch.int64)
        peak = masked.argmax(dim=-1, keepdim=True)
        pos = peak + off[None, None, :]
        padded = F.pad(masked, (W, W), value=-1e9)
        local_z = torch.gather(padded, dim=-1, index=pos + W)
        weights = F.softmax(local_z, dim=-1)
        local_lc = self.log_pitch_centers[pos.clamp(0, self.n_pitch - 1)]
        pitch_hz = torch.exp((weights * local_lc).sum(dim=-1))
        if history is not None:
            return pitch_hz, conf, states
        return pitch_hz, conf


def _eval_onnx_const(graph: onnx.GraphProto, target_name: str, init_names: set[str], by_out: dict) -> np.ndarray | None:
    if not target_name:
        return None
    if target_name in init_names:
        for t in graph.initializer:
            if t.name == target_name:
                return onnx.numpy_helper.to_array(t)
    needed: list[onnx.NodeProto] = []
    visited: set[str] = set()

    def dfs(name: str) -> bool:
        if not name or name in visited or name in init_names:
            return True
        node = by_out.get(name)
        if node is None:
            return False
        visited.add(name)
        for inp in node.input:
            if not dfs(inp):
                return False
        needed.append(node)
        return True

    if not dfs(target_name):
        return None
    sub_inits = [t for t in graph.initializer if any(t.name in n.input for n in needed)]
    for dtype in (onnx.TensorProto.INT64, onnx.TensorProto.FLOAT):
        out_vi = onnx.helper.make_tensor_value_info(target_name, dtype, None)
        sub_g = onnx.helper.make_graph(needed, "const_eval", [], [out_vi], initializer=sub_inits)
        sub_m = onnx.helper.make_model(sub_g, opset_imports=[onnx.helper.make_opsetid("", 18)])
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        try:
            sess = ort.InferenceSession(sub_m.SerializeToString(), so, providers=["CPUExecutionProvider"])
            return np.asarray(sess.run(None, {})[0])
        except Exception:
            continue
    return None


def fuse_causal_pads_into_convs(model: onnx.ModelProto) -> int:
    """Fold constant zero causal Pad nodes directly into ONNX Conv.pads for full NCHWc fusion."""
    g = model.graph
    init_names = {t.name for t in g.initializer}
    by_out = {o: n for n in g.node for o in n.output}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for n in g.node:
        for inp in n.input:
            consumers.setdefault(inp, []).append(n)
    fused = 0
    to_remove: list[onnx.NodeProto] = []
    for n in list(g.node):
        if n.op_type != "Pad":
            continue
        mode = "constant"
        for a in n.attribute:
            if a.name == "mode":
                mode = a.s.decode() if isinstance(a.s, bytes) else str(a.s)
        if mode != "constant":
            continue
        outs = consumers.get(n.output[0], [])
        if len(outs) != 1 or outs[0].op_type != "Conv":
            continue
        pads = _eval_onnx_const(g, n.input[1], init_names, by_out) if len(n.input) > 1 else None
        if pads is None:
            continue
        if len(n.input) > 2 and n.input[2]:
            cval = _eval_onnx_const(g, n.input[2], init_names, by_out)
            if cval is None or float(np.max(np.abs(cval))) != 0.0:
                continue
        pads = pads.ravel()
        rank = len(pads) // 2
        if rank not in (3, 4):
            continue
        if any(int(pads[i]) != 0 for i in (0, 1, rank, rank + 1)):
            continue
        sp = rank - 2
        sp_beg = [int(pads[2 + i]) for i in range(sp)]
        sp_end = [int(pads[rank + 2 + i]) for i in range(sp)]
        conv = outs[0]
        found = False
        for a in conv.attribute:
            if a.name == "pads":
                old = list(a.ints)
                a.ints[:] = [old[i] + sp_beg[i] for i in range(sp)] + [old[sp + i] + sp_end[i] for i in range(sp)]
                found = True
        if not found:
            conv.attribute.append(onnx.helper.make_attribute("pads", sp_beg + sp_end))
        for idx, inp in enumerate(conv.input):
            if inp == n.output[0]:
                conv.input[idx] = n.input[0]
        to_remove.append(n)
        fused += 1
    for n in to_remove:
        g.node.remove(n)
    return fused


def export_model_to_onnx(
    model: HSPENet,
    out_onnx: Path,
    verify: bool = True,
) -> dict:
    model = model.eval().cpu()
    wrapper = ExportHSPEONNX(model).eval().cpu()

    sample_audio = torch.sin(
        torch.arange(32000, dtype=torch.float32) * (2.0 * math.pi * 440.0 / 16000.0)
    )[None]
    # Use full-range endpoints slightly outside first/last bin center to prevent float32 edge clipping
    fmin_val = float(model.pitch_bin_centers[0].item()) * 0.999
    fmax_val = float(model.pitch_bin_centers[-1].item()) * 1.001
    fmin = torch.tensor(fmin_val, dtype=torch.float32)
    fmax = torch.tensor(fmax_val, dtype=torch.float32)

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    use_dynamo = model.bigru is None
    stateful = model.cfg.causal and model.bigru is not None
    with torch.no_grad():
        if use_dynamo:
            dynamic_shapes = {
                "audio": {1: torch.export.Dim("samples", min=320)},
                "fmin": None,
                "fmax": None,
            }
            torch.onnx.export(
                wrapper,
                (sample_audio, fmin, fmax),
                str(out_onnx),
                input_names=["audio", "fmin", "fmax"],
                output_names=["pitch", "confidence"],
                opset_version=18,
                dynamo=True,
                dynamic_shapes=dynamic_shapes,
                external_data=False,
            )
        else:
            # The legacy exporter emits a standard ONNX GRU.
            args = (sample_audio, fmin, fmax)
            inputs = ["audio", "fmin", "fmax"]
            outputs = ["pitch", "confidence"]
            axes = {"audio": {1: "samples"}, "pitch": {1: "frames"}, "confidence": {1: "frames"}}
            if stateful:
                args += (torch.zeros(1, 2, model.cfg.bigru_hidden),)
                inputs.append("history")
                outputs.append("states")
                axes.update(history={1: "committed"}, states={1: "frames"})
            torch.onnx.export(
                wrapper, args, str(out_onnx), input_names=inputs, output_names=outputs,
                opset_version=18, dynamo=False, dynamic_axes=axes,
            )

    om = onnx.load(str(out_onnx))
    if stateful:
        # Batch callers may omit history. ORT exposes this as an overridable initializer.
        empty = np.empty((1, 0, model.cfg.bigru_hidden), dtype=np.float32)
        om.graph.initializer.append(onnx.numpy_helper.from_array(empty, "history"))
    gru_clip = float(getattr(model.cfg, "gru_clip", 0.0))
    if gru_clip > 0.0:
        for n in om.graph.node:
            if n.op_type == "GRU":
                for a in list(n.attribute):
                    if a.name == "clip":
                        n.attribute.remove(a)
                n.attribute.append(onnx.helper.make_attribute("clip", gru_clip))
    if stateful or gru_clip > 0.0:
        onnx.checker.check_model(om)
    n_pads_fused = fuse_causal_pads_into_convs(om)
    meta = {
        "sample_rate": str(model.cfg.sample_rate),
        "hop_size": str(model.cfg.hop_size),
        "fmin": str(fmin_val),
        "fmax": str(fmax_val),
        "causal": str(model.cfg.causal),
        "use_bigru": str(model.cfg.use_bigru),
        "symmetric_bigru": str(model.cfg.symmetric_bigru),
        "local_offline_rms": str(bool(getattr(model.cfg, "local_offline_rms", False))),
        "bounded_horizon": str(bool(getattr(model.cfg, "bounded_horizon", False))),
        "gru_clip": str(gru_clip),
        "bpo": str(model.cfg.bpo),
        "pads_fused": str(n_pads_fused),
    }
    if stateful:
        # Cached GRU activations cover all older context. Retain the temporal
        # convolution span, the centered analysis window and one phase frame.
        left, _ = model.receptive_field_frames()
        meta["stream_left_frames"] = str(left + max(model.cfg.windows) // (2 * model.cfg.hop_size) + 1)
    for k, v in meta.items():
        p = om.metadata_props.add()
        p.key = k
        p.value = v
    onnx.save(om, str(out_onnx), save_as_external_data=False)

    report = {
        "onnx_path": str(out_onnx),
        "onnx_bytes": out_onnx.stat().st_size,
        "params": sum(p.numel() for p in model.parameters()),
    }

    if verify:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(out_onnx), opts, providers=["CPUExecutionProvider"])
        max_pitch_err_cents = 0.0
        max_conf_err = 0.0
        rng = np.random.default_rng(123)
        for length in (1600, 16000, 48320):
            t = np.arange(length, dtype=np.float32) / 16000.0
            sig = (
                0.5 * np.sin(2 * np.pi * 330.0 * t)
                + 0.25 * np.sin(2 * np.pi * 660.0 * t)
                + 0.05 * rng.standard_normal(length)
            ).astype(np.float32)
            with torch.no_grad():
                z, c_log, _ = model(torch.from_numpy(sig)[None])
                p_ref, in_b = decode_pitch_hz(
                    z,
                    model.log_pitch_centers,
                    decode_window=model.cfg.decode_window,
                    fmin=float(fmin),
                    fmax=float(fmax),
                )
                c_ref = torch.where(in_b, torch.sigmoid(c_log), torch.zeros_like(c_log))
                p_ref = p_ref[0].numpy()
                c_ref = c_ref[0].numpy()

            p_ort, c_ort = sess.run(
                ["pitch", "confidence"],
                {
                    "audio": sig[None],
                    "fmin": np.array(fmin.item(), np.float32),
                    "fmax": np.array(fmax.item(), np.float32),
                },
            )
            p_ort, c_ort = p_ort[0], c_ort[0]
            assert len(p_ort) == len(p_ref), f"Length mismatch {len(p_ort)} vs {len(p_ref)}"
            sl = slice(1, -1) if len(p_ort) > 4 else slice(None)
            c_err = float(np.max(np.abs(c_ort[sl] - c_ref[sl])))
            # Ignore exact float32 argmax ties (<1e-3 logit margin) that only occur on untrained random weights
            top2 = torch.topk(z[0], k=2, dim=-1).values
            non_tied = ((top2[:, 0] - top2[:, 1]) > 1e-3).numpy()[sl]
            p_diff = np.abs(1200.0 * np.log2(np.maximum(p_ort[sl], 1.0) / np.maximum(p_ref[sl], 1.0)))
            p_err = float(np.max(p_diff[non_tied])) if np.any(non_tied) else 0.0
            max_conf_err = max(max_conf_err, c_err)
            max_pitch_err_cents = max(max_pitch_err_cents, p_err)

        report["max_pitch_err_cents"] = round(max_pitch_err_cents, 4)
        report["max_conf_err"] = round(max_conf_err, 5)
        if max_conf_err > 1e-3 or max_pitch_err_cents > 0.5:
            raise RuntimeError(
                f"ONNX numerical check failed: pitch_err={max_pitch_err_cents:.4f}c, conf_err={max_conf_err:.5f}"
            )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True, help="Path to weights.pt")
    parser.add_argument("--out", type=Path, default=None, help="Output .onnx path")
    parser.add_argument("--windowed-offline", action="store_true",
                        help="Embed the rolling Offline inference policy in the ONNX graph")
    args = parser.parse_args()

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    cfg = HSPEConfig.from_dict(ckpt["config"])
    model = HSPENet(cfg).eval()
    model.load_state_dict(ckpt["state_dict"])

    out_onnx = args.out or args.weights.with_name("model.onnx")
    report = export_model_to_onnx(model, out_onnx, verify=True)
    if args.windowed_offline or ckpt.get("windowed_offline", False):
        from .windowed_onnx import window_offline

        wrapped = window_offline(onnx.load(out_onnx))
        onnx.save(wrapped, out_onnx)
        report.update(windowed_offline=True, onnx_bytes=out_onnx.stat().st_size)
    out_onnx.with_name("export.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
