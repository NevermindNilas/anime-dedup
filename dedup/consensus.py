"""Multi-encode consensus change statistics.

Several independent encodes of the same frames carry the same true change s but independent
compression noise n_e:  d_e = Y_e[i] - Y_e[i-1] = s + n_e.  The mean over encode pairs of d_a * d_b
is an estimate of s^2 in which the noise cancels, so duplicates read ~0 however noisy each encode is.
All statistics are computed at the working resolution (see video.to_work).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

CELL = 8      # fine cell size for the stored cross-power map
LF = 64       # window for the low-frequency (fade / global shift) statistic


def _pool(x: torch.Tensor, k: int) -> torch.Tensor:
    return F.avg_pool2d(x, k, k, ceil_mode=True, count_include_pad=False)


def pair_stats(d: torch.Tensor, dc: torch.Tensor | None = None) -> dict:
    """d: (E,1,H,W) signed luma differences of E encodes for one frame pair (0..255 scale).
    dc: optional (E,2,H,W) signed chroma (Cb, Cr) differences.
    Returns cross-power maps (float16-able) and per-encode scalars.
    """
    E = d.shape[0]
    # sum_{a<b} d_a d_b = ((sum d)^2 - sum d^2) / 2
    s1 = d.sum(0, keepdim=True)
    s2 = (d * d).sum(0, keepdim=True)
    npair = E * (E - 1) / 2
    cross = (s1 * s1 - s2) / (2 * npair)            # (1,1,H,W) estimate of s^2 per pixel
    c8 = _pool(cross, CELL)[0, 0]                    # mean cross-power per 8x8 cell
    p8 = _pool(s2 / E, CELL)[0, 0]                   # mean single-encode power (signal + noise) per cell
    # low-frequency: cross-product of block means (coherent shift), 64x64 windows at stride 32
    m = _pool(d, CELL)                               # (E,1,h8,w8) signed means
    k = LF // CELL
    mm = F.avg_pool2d(m, k, k // 2, ceil_mode=True, count_include_pad=False)
    t1 = mm.sum(0); t2 = (mm * mm).sum(0)
    lf = ((t1 * t1 - t2) / (2 * npair))[0]
    out = dict(c8=c8, p8=p8, lf=lf)
    # per-encode scalars: how noisy each encode's own difference is
    a = d.abs()
    out["mean_abs"] = a.mean((1, 2, 3))
    out["bmax16"] = _pool(a, 16).amax((1, 2, 3))    # largest 16x16 block mean |diff| (single-encode block metric)
    out["tot_pow"] = s2[0, 0].mean() / E            # mean d^2 (signal + noise)
    if dc is not None:
        c1 = dc.sum(0, keepdim=True); c2 = (dc * dc).sum(0, keepdim=True)
        cc = ((c1 * c1 - c2) / (2 * npair)).sum(1, keepdim=True)
        out["cc16"] = _pool(cc, 16)[0, 0]
    return out


def window_rms(c8: torch.Tensor, win: int = 16) -> torch.Tensor:
    """RMS consensus change over win x win windows at stride 8, from the 8x8 cross-power map (h8,w8)."""
    k = win // CELL
    x = c8[None, None].float()
    if k > 1:
        x = F.avg_pool2d(x, k, 1)
    return x.clamp_min(0).sqrt()[0, 0]
