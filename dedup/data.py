"""Training data: crops of consecutive frame pairs decoded on the fly from every encode of every segment."""
from __future__ import annotations

import json
import random
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, get_worker_info

from .labels import cell_maps, effective, final_maps, T_LO, T_HI, EncodeAware, encode_rms, to_grid, luma_u8
from .video import to_work_u8, stream_fps

ROOT = Path(__file__).resolve().parents[1] / "data"


def segment_list(split: str) -> list[Path]:
    vids = json.load(open(ROOT / "meta/videos.json"))
    out = []
    for v in vids:
        film = v.get("era") == "pre2000"     # film-sourced shows (grain + gate weave on every frame) are kept apart
        if (split == "film") != film or (split != "film" and v["split"] != split):
            continue
        for s in sorted((ROOT / "seg" / v["id"]).glob("s*")):
            if (s / "consensus.npz").exists():
                out.append(s)
    return out


def load_cells(seg: Path):
    """(idx array, cells float16 (N,3,h,w)) with an on-disk cache."""
    f = seg / "cells.npy"
    z = np.load(seg / "consensus.npz")
    if not f.exists():
        import os
        tmp = seg / f"cells.{os.getpid()}.tmp.npy"
        np.save(tmp, cell_maps(z))
        os.replace(tmp, f)
    return z["idx"], np.load(f, mmap_mode="r")


def load_strength(seg: Path):
    """(idx array, final strength maps float16 (N,h,w)) with an on-disk cache (see labels.final_maps)."""
    import os
    f = seg / "strength_v3.npy"
    idx, cells = load_cells(seg)
    if not f.exists():
        tmp = seg / f"strength.{os.getpid()}.tmp.npy"
        np.save(tmp, final_maps(cells, idx))
        os.replace(tmp, f)
    return idx, np.load(f, mmap_mode="r")


def encodes_of(seg: Path) -> list[tuple[Path, int]]:
    """[(file, frame index offset)] for every encode of the segment."""
    meta = json.load(open(seg.parent / "meta.json"))
    t0 = meta["segments"][int(seg.name[1:])][0]
    out = []
    for f in sorted(seg.glob("*.mkv")):
        out.append((f, -1 if f.stem.startswith("re_") else 0))
    return out, t0


class Reader:
    """Sequential decoder of one encode starting near a frame index; yields (n, work-res uint8 CHW tensor)."""

    def __init__(self, path: Path, offset_t0: float | None, start: int, threads: int = 1):
        self.c = av.open(str(path))
        s = self.c.streams.video[0]
        s.codec_context.thread_type = "AUTO"
        s.codec_context.thread_count = threads
        self.fps = stream_fps(s)
        self.tb = float(s.time_base)
        self.off = int(round(offset_t0 * self.fps)) if offset_t0 is not None else 0
        t = max((start - self.off) / self.fps - 0.05, 0)
        try:
            self.c.seek(int(t / self.tb), stream=s, backward=True, any_frame=False)
        except Exception:
            pass
        self.it = self.c.decode(s)
        self.start = start

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            f = next(self.it)
            if f.pts is None:
                continue
            n = int(round(f.pts * self.tb * self.fps)) + self.off
            if n < self.start:
                continue
            return n, torch.from_numpy(to_work_u8(f.to_ndarray(format="rgb24"))).permute(2, 0, 1)

    def close(self):
        self.c.close()


class PairCrops(IterableDataset):
    def __init__(self, split="train", crop=256, run=48, seed=0, p_strong=0.3, p_undecided=0.4, p_far=0.25, re_weight=1.0, n_crops=2):
        self.segs = segment_list(split)
        self.crop, self.run, self.seed = crop, run, seed
        self.p_strong, self.p_undecided, self.p_far, self.re_weight, self.n_crops = p_strong, p_undecided, p_far, re_weight, n_crops

    def _stream(self, rng: random.Random):
        """One visit: a run of consecutive pairs from a random encode of a random segment."""
        seg = rng.choice(self.segs)
        idx, cells = load_strength(seg)
        encs, t0 = encodes_of(seg)
        w = [self.re_weight if f.stem.startswith("re_") else 1.0 for f, _ in encs]
        f, flag = rng.choices(encs, w)[0]
        first, last = int(idx[0]) - 1, int(idx[-1])
        start = rng.randint(first, max(first, last - self.run))
        pos = {int(n): k for k, n in enumerate(idx)}
        try:
            rd = Reader(f, t0 if flag == -1 else None, start)
        except Exception:
            return
        # run: frames of the current strict duplicate run (every step between neighbours < T_LO/2), ending at the
        # previous frame; steps[k] is the strength map of the step run[k] -> run[k+1].
        run, steps = [], []
        prev = None
        C = self.crop
        try:
            for _ in range(self.run + 1):
                try:
                    n, x = next(rd)
                except Exception:
                    break
                if n > last:
                    break
                if prev is None or n != prev[0] + 1 or n not in pos:
                    run, steps = [(n, x)], []
                    prev = (n, x)
                    continue
                E = torch.from_numpy(np.asarray(cells[pos[n]], dtype=np.float32))
                s = float(E.max())
                strict = s < 0.2
                a_n, a = prev
                Ep = E
                if strict and len(run) > 1 and rng.random() < self.p_far:
                    # reference further back inside the strict duplicate run: label = sum of all steps in between
                    j = rng.randrange(len(run) - 1)
                    a_n, a = run[j]
                    Ep = E + sum(steps[j:])
                keep = 1.0
                if s > 12:
                    keep = self.p_strong
                elif T_LO <= s <= T_HI:
                    keep = self.p_undecided
                if rng.random() < keep:
                    for _ in range(self.n_crops):
                        yield self._crop(rng, a, x, Ep, C, seg, f, n, a_n)
                if strict:
                    run.append((n, x)); steps.append(E)
                    run, steps = run[-5:], steps[-4:]
                else:
                    run, steps = [(n, x)], []
                prev = (n, x)
        finally:
            rd.close()

    def _crop(self, rng, a, b, E, C, seg, f, n, a_n):
        H, W = b.shape[-2:]
        eh, ew = E.shape
        if (eh, ew) != (-(-H // 16), -(-W // 16)):      # tier with another working size: resample the label grid
            E = F.adaptive_max_pool2d(E[None, None], (-(-H // 16), -(-W // 16)))[0, 0] if eh >= -(-H // 16) else F.interpolate(E[None, None], size=(-(-H // 16), -(-W // 16)), mode="nearest")[0, 0]
            eh, ew = E.shape
        cs = C // 16
        my, mx = (H - C) // 16, (W - C) // 16
        pos_cells = (E > T_HI).nonzero()
        if len(pos_cells) and rng.random() < 0.5:
            cy, cx = pos_cells[rng.randrange(len(pos_cells))].tolist()
            y0 = min(max(cy - rng.randrange(cs), 0), my); x0 = min(max(cx - rng.randrange(cs), 0), mx)
        else:
            y0, x0 = rng.randint(0, my), rng.randint(0, mx)
        ca = a[:, y0 * 16:y0 * 16 + C, x0 * 16:x0 * 16 + C]; cb = b[:, y0 * 16:y0 * 16 + C, x0 * 16:x0 * 16 + C]
        e = E[y0:y0 + cs, x0:x0 + cs]
        if rng.random() < 0.5:
            ca, cb, e = ca.flip(-1), cb.flip(-1), e.flip(-1)
        if rng.random() < 0.5:
            ca, cb = cb, ca
        return dict(a=ca.contiguous(), b=cb.contiguous(), e=e.contiguous().clone(), fs=float(E.max()), gap=n - a_n)

    def __iter__(self):
        wi = get_worker_info()
        rng = random.Random(self.seed * 1000 + (wi.id if wi else 0) + 17)
        K = 4
        streams = [self._stream(rng) for _ in range(K)]
        while True:
            for k in range(K):
                try:
                    yield next(streams[k])
                except StopIteration:
                    streams[k] = self._stream(rng)


class PairFrames(PairCrops):
    """Full working-resolution frame pairs (no cropping), sampled for class balance.

    Yields dict(a, b: uint8 (3,H,W); e: float16 (ceil(H/16), ceil(W/16)) strength map).
    """

    def __init__(self, split="train", run=24, seed=0, p_dup=1.0, p_undecided=0.5, p_weak=1.0, p_strong=0.15, p_far=0.25, re_weight=1.0, far_depth=4):
        self.segs = segment_list(split)
        self.run, self.seed, self.far_depth = run, seed, far_depth
        self.p_dup, self.p_undecided, self.p_weak, self.p_strong, self.p_far, self.re_weight = p_dup, p_undecided, p_weak, p_strong, p_far, re_weight

    def _stream(self, rng: random.Random):
        seg = rng.choice(self.segs)
        idx, cells = load_strength(seg)
        encs, t0 = encodes_of(seg)
        w = [self.re_weight if f.stem.startswith("re_") else 1.0 for f, _ in encs]
        f, flag = rng.choices(encs, w)[0]
        first, last = int(idx[0]) - 1, int(idx[-1])
        start = rng.randint(first, max(first, last - self.run))
        pos = {int(n): k for k, n in enumerate(idx)}
        WARM = 3                                   # extra leading pairs that only feed the encode-aware state
        try:
            rd = Reader(f, t0 if flag == -1 else None, max(first, start - WARM))
        except Exception:
            return
        run, steps = [], []
        prev = None
        ea = EncodeAware()
        try:
            for _ in range(self.run + 1 + WARM):
                try:
                    n, x = next(rd)
                except Exception:
                    break
                if n > last:
                    break
                y = luma_u8(x)
                if prev is None or n != prev[0] + 1 or n not in pos:
                    run, steps = [(n, x)], []
                    prev = (n, x, y)
                    ea.reset()
                    continue
                H, W = x.shape[-2:]
                gh, gw = -(-H // 16), -(-W // 16)
                M = to_grid(torch.from_numpy(np.asarray(cells[pos[n]], dtype=np.float32)), gh, gw)
                E = ea.step(M, encode_rms(prev[2], y, gh, gw))
                if n <= start:
                    run, steps = [(n, x)], []
                    prev = (n, x, y)
                    continue
                s = float(E.max())
                strict = s < 0.2
                a = prev[1]
                Ep = E
                if strict and len(run) > 1 and rng.random() < self.p_far:
                    j = rng.randrange(len(run) - 1)
                    a = run[j][1]
                    Ep = E + sum(steps[j:])
                keep = self.p_dup if s < T_LO else self.p_undecided if s <= T_HI else self.p_weak if s < 8 else self.p_strong
                if rng.random() < keep:
                    yield dict(a=a, b=x, e=Ep.to(torch.float16))
                if strict:
                    run.append((n, x)); steps.append(E)
                    run, steps = run[-(self.far_depth + 1):], steps[-self.far_depth:]
                else:
                    run, steps = [(n, x)], []
                prev = (n, x, y)
        finally:
            rd.close()
