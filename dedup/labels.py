"""Frame-pair labels from consensus statistics."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def strengths(z) -> dict:
    """Per-pair change strengths (8-bit levels) from a consensus.npz."""
    c8 = torch.from_numpy(z["c8"]).float()[:, None]              # (N,1,h8,w8) cross-power
    loc16 = F.avg_pool2d(c8, 2, 1).clamp_min(0).sqrt().flatten(1).amax(1)
    loc32 = F.avg_pool2d(c8, 4, 2).clamp_min(0).sqrt().flatten(1).amax(1)
    loc8 = c8.clamp_min(0).sqrt().flatten(1).amax(1)
    lf = torch.from_numpy(z["lf"]).float().clamp_min(0).sqrt().flatten(1).amax(1)
    glob = c8.mean((1, 2, 3)).clamp_min(0).sqrt()
    cc = torch.from_numpy(z["cc16"]).float().clamp_min(0).sqrt().flatten(1).amax(1)
    return dict(loc8=loc8.numpy(), loc16=loc16.numpy(), loc32=loc32.numpy(), lf=lf.numpy(), glob=glob.numpy(), chroma=cc.numpy())


# ---- label policy -------------------------------------------------------------------------------
# Strengths are RMS consensus change in 8-bit levels. A pair/cell is
#   duplicate  when its effective strength is below T_LO,
#   changed    when above T_HI,
#   undecided  in between (excluded from training losses and from scoring).
T_LO, T_HI = 0.35, 2.5
K_LF = 3.0      # a coherent shift over a 64x64 area counts 3x (fades / global brightness steps)
K_CHROMA = 0.8  # chroma-only change


def cell_maps(z) -> np.ndarray:
    """(N,3,h16,w16) float16: local, low-frequency and chroma strength per stride-16 cell."""
    c8 = torch.from_numpy(z["c8"]).float()[:, None]
    r16 = F.avg_pool2d(c8, 2, 1).clamp_min(0).sqrt()
    loc = F.max_pool2d(r16, 3, 2, 1)
    h, w = loc.shape[-2:]
    # lf windows are 64 px at stride 32: window i covers pixels [32i, 32i+64), i.e. cells 2i..2i+3.
    # Each cell takes the largest of the windows that contain it (i = y//2 and y//2 - 1, same in x).
    lf0 = torch.from_numpy(z["lf"]).float()[:, None].clamp_min(0).sqrt()
    up = lf0.repeat_interleave(2, 2).repeat_interleave(2, 3)
    up = F.pad(up, (0, max(0, w - up.shape[-1]), 0, max(0, h - up.shape[-2])), mode="replicate")[..., :h, :w]
    sh = F.pad(up, (2, 0, 2, 0), mode="replicate")[..., :h, :w]
    shy = F.pad(up, (0, 0, 2, 0), mode="replicate")[..., :h, :w]
    shx = F.pad(up, (2, 0, 0, 0), mode="replicate")[..., :h, :w]
    lf = torch.maximum(torch.maximum(up, sh), torch.maximum(shy, shx))
    cc = torch.from_numpy(z["cc16"]).float()[:, None].clamp_min(0).sqrt()
    cc = F.max_pool2d(cc, 3, 1, 1)[..., :h, :w]
    if cc.shape[-2:] != (h, w):
        cc = F.interpolate(cc, size=(h, w), mode="nearest")
    return torch.cat([loc, lf, cc], 1).numpy().astype(np.float16)


def effective(cells) -> "torch.Tensor | np.ndarray":
    """Effective strength map from the 3-channel cell maps (..., 3, h, w) -> (..., h, w)."""
    if isinstance(cells, np.ndarray):
        return np.maximum(np.maximum(cells[..., 0, :, :], K_LF * cells[..., 1, :, :]), K_CHROMA * cells[..., 2, :, :])
    return torch.maximum(torch.maximum(cells[..., 0, :, :], K_LF * cells[..., 1, :, :]), K_CHROMA * cells[..., 2, :, :])


def to_label(strength):
    """1 = changed, 0 = duplicate, -1 = undecided."""
    if isinstance(strength, np.ndarray):
        return np.where(strength > T_HI, 1, np.where(strength < T_LO, 0, -1)).astype(np.int8)
    return torch.where(strength > T_HI, 1, torch.where(strength < T_LO, 0, -1))


# ---- drift-aware final strength maps -------------------------------------------------------------
DRIFT_K = 0        # drift accumulation disabled: summed magnitudes also pile up master noise (see notes)
DRIFT_FLOOR = 0.15  # typical consensus noise floor, not counted as drift


def final_maps(cells: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """(N,h,w) float16 strength maps used for labels.

    A cell is 'changed' when its own pair strength exceeds T_HI. It is a 'duplicate' only when the pair strength
    AND the faint change accumulated over the previous DRIFT_K pairs stay below T_LO: a low-bitrate encoder may
    hold the picture through a slow drift and then show all of it in one frame, so such pairs are left undecided.
    """
    E = torch.from_numpy(effective(np.asarray(cells, dtype=np.float32)))
    N = E.shape[0]
    idx = np.asarray(idx)
    out = E.clone()
    acc = torch.zeros_like(E[0])
    hist = []
    for k in range(N):
        if k > 0 and idx[k] != idx[k - 1] + 1:
            hist = []
        drift = E[k].clone()
        alive = torch.ones_like(E[k], dtype=torch.bool)
        for prev in reversed(hist[-DRIFT_K:] if DRIFT_K else []):
            alive &= prev <= T_HI                     # a clear change refreshed that cell
            drift += torch.where(alive, (prev - DRIFT_FLOOR).clamp_min(0), torch.zeros_like(prev))
        und = (E[k] <= T_HI) & (drift >= T_LO)
        out[k] = torch.where(und, torch.maximum(E[k], torch.full_like(E[k], 0.5 * (T_LO + T_HI))), torch.where(E[k] <= T_HI, drift, E[k]))
        hist.append(E[k])
    return out.numpy().astype(np.float16)


# ---- encode-aware refinement ----------------------------------------------------------------------
# Labels come from the master (consensus of the good encodes). A low-bitrate encoder can skip a small change at
# the frame where it happens and deliver it one to three frames later. For that encode the picture then really
# changes on a frame the master calls a duplicate, and nothing changes on the frame the master calls changed.
# EncodeAware walks an encode's pairs in order and marks both situations as undecided for that encode.
U_VALUE = 1.0          # written into cells that are undecided for this encode (between T_LO and T_HI)
SHOWN_FRAC = 0.4       # an encode "shows" a master change when its own RMS difference reaches this share of it
PEND_AGE = 3           # pairs after a master change in which a late / partial arrival is possible
ARRIVE_MIN = 2.0       # smallest encode RMS difference that counts as a late arrival


def encode_rms(prev_y: torch.Tensor, cur_y: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """RMS luma difference of one encode per stride-16 cell, with the same window geometry as the master maps."""
    d2 = (cur_y - prev_y) ** 2
    p8 = F.avg_pool2d(d2[None, None], 8, 8, ceil_mode=True, count_include_pad=False)
    r = F.avg_pool2d(p8, 2, 1).sqrt()
    r = F.max_pool2d(r, 3, 2, 1, ceil_mode=True)[0, 0][:gh, :gw]
    if r.shape != (gh, gw):
        r = F.pad(r[None, None], (0, gw - r.shape[1], 0, gh - r.shape[0]), mode="replicate")[0, 0]
    return r


def to_grid(m: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """Resample a master strength map to another cell grid (encodes whose working size differs)."""
    if tuple(m.shape) == (gh, gw):
        return m
    if m.shape[0] >= gh:
        return F.adaptive_max_pool2d(m[None, None], (gh, gw))[0, 0]
    return F.interpolate(m[None, None], size=(gh, gw), mode="nearest")[0, 0]


class EncodeAware:
    """Per-encode label refinement, fed with the pairs of one encode in order.

    1. Unshown change: a cell the master marks changed while this encode's own difference there stays below
       SHOWN_FRAC of it -> undecided (the encoder skipped or postponed the update).
    2. Late or partial arrival: a cell the master does NOT mark changed in this pair, but did within the previous
       PEND_AGE pairs, where this encode's own difference reaches ARRIVE_MIN -> undecided (part of that earlier
       change is being delivered now; the picture visibly changes in this encode).
    Differences in cells with no recent master change are compression noise and keep their duplicate label.
    """

    def __init__(self):
        self.hist = []

    def reset(self):
        self.hist = []

    def step(self, m: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """m: master strength map on the encode's grid, r: encode_rms of the same pair. Returns the refined map."""
        if self.hist and self.hist[0].shape != m.shape:
            self.hist = []
        out = m.clone()
        chg = m > T_HI
        unshown = chg & (r < SHOWN_FRAC * m.clamp(max=8.0))
        out[unshown] = U_VALUE
        if self.hist:
            recent = torch.stack(self.hist).amax(0)
            arr = recent & ~chg & (r >= ARRIVE_MIN)
            out[arr] = torch.maximum(out[arr], torch.full_like(out[arr], U_VALUE))
        self.hist.append(F.max_pool2d(chg[None, None].float(), 3, 1, 1)[0, 0] > 0)
        self.hist = self.hist[-PEND_AGE:]
        return out


def luma_u8(x: torch.Tensor) -> torch.Tensor:
    """(3,H,W) uint8 -> (H,W) float32 luma."""
    x = x.float()
    return 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
