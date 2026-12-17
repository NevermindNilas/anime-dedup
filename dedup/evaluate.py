"""Score every consecutive frame pair of a segment encode with the model and/or the baselines."""
from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import torch

from .labels import effective, T_LO, T_HI
from .data import load_cells, encodes_of
from .video import to_work, stream_fps
from . import gpu_gate


def native_frames(path: Path, t0: float | None, first: int, last: int, threads: int = 2):
    """Yield (n, native uint8 HWC ndarray) for frame indices first..last of an encode."""
    c = av.open(str(path))
    s = c.streams.video[0]
    s.codec_context.thread_type = "AUTO"; s.codec_context.thread_count = threads
    fps = stream_fps(s); tb = float(s.time_base)
    off = int(round(t0 * fps)) if t0 is not None else 0
    try:
        for f in c.decode(s):
            if f.pts is None:
                continue
            n = int(round(f.pts * tb * fps)) + off
            if n < first:
                continue
            if n > last:
                break
            yield n, f.to_ndarray(format="rgb24")
    finally:
        c.close()


@torch.no_grad()
def score_encode(seg: Path, enc: Path, model=None, baselines: dict | None = None, device="cuda", max_pairs: int | None = None, start: int = 0, gate=True, amp=True):
    """Returns dict with n (frame index of B), strength, logit and baseline scores for consecutive pairs."""
    idx, cells = load_cells(seg)
    _, t0 = encodes_of(seg)
    pos = {int(n): k for k, n in enumerate(idx)}
    first = int(idx[0]) - 1 + start
    last = int(idx[-1]) if max_pairs is None else min(int(idx[-1]), first + max_pairs)
    out = dict(n=[], logit=[], **{k: [] for k in (baselines or {})})
    prev = None
    batch_a, batch_b, batch_n = [], [], []

    def flush():
        if not batch_n:
            return
        if gate and device != "cpu":
            gpu_gate.wait_free()
        a = torch.stack(batch_a).to(device).float().div_(255); b = torch.stack(batch_b).to(device).float().div_(255)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device != "cpu"):
            lg, _ = model(a.contiguous(memory_format=torch.channels_last), b.contiguous(memory_format=torch.channels_last))
        out["logit"] += lg.float().cpu().tolist(); out["n"] += batch_n
        batch_a.clear(); batch_b.clear(); batch_n.clear()

    for n, rgb in native_frames(enc, t0 if enc.stem.startswith("re_") else None, first, last):
        full = torch.from_numpy(rgb).to(device).permute(2, 0, 1)[None].float()
        work = to_work(full).round_().clamp_(0, 255).to(torch.uint8)[0] if model is not None else None
        if prev is not None and n == prev[0] + 1 and n in pos:
            if baselines:
                if gate and device != "cpu":
                    gpu_gate.wait_free()
                for k, (fn, _, _) in baselines.items():
                    out[k].append(fn(prev[1], full))
                if model is None:
                    out["n"].append(n)
            if model is not None:
                batch_a.append(prev[2]); batch_b.append(work); batch_n.append(n)
                if len(batch_n) >= 16:
                    flush()
        prev = (n, full if baselines else None, work)
    if model is not None:
        flush()
    ns = np.array(out["n"])
    k = np.array([pos[int(n)] for n in ns], dtype=int)
    E = effective(np.asarray(cells[k], dtype=np.float32)) if len(k) else np.zeros((0, 1, 1), np.float32)
    res = dict(n=ns, strength=E.reshape(len(k), -1).max(1) if len(k) else np.zeros(0))
    if model is not None:
        res["logit"] = np.array(out["logit"], dtype=np.float32)
    for kk in (baselines or {}):
        res[kk] = np.array(out[kk], dtype=np.float32)
    return res


def rates(pred_changed: np.ndarray, strength: np.ndarray) -> dict:
    """keep = share of real changes kept, drop = share of duplicates detected, n counts; undecided pairs are not scored."""
    chg = strength > T_HI; dup = strength < T_LO
    return dict(keep=float(pred_changed[chg].mean()) if chg.any() else float("nan"),
                dup=float((~pred_changed[dup]).mean()) if dup.any() else float("nan"),
                n_chg=int(chg.sum()), n_dup=int(dup.sum()), n_und=int((~chg & ~dup).sum()))
