"""Frame pool: decoded runs in, balanced training batches out, everything on the GPU (kernels: cuda/ingest.cu).

    pool = FramePool(budget_gb=8)
    done = pool.add_run(planes, master, Layout.yuv420p(1080, 1920), colorspace=1)     # ~150 per second; reuse `planes` once done.query()
    b = pool.sample(64)                                                               # b.size, b.desc, b.labels, b.frames

add_run uploads and converts on its own stream. Nothing here waits for the GPU: the strength maxima of a run come back
asynchronously and its pairs join the table when that copy has completed. Frames live in one ring per working size.
Between sample() and enqueueing the last kernel that reads its batch at most `guard` new frames per ring may be added
(sample() never hands out slots inside that window); everything older is protected by stream events.
"""
from __future__ import annotations

import ctypes
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from .labels import T_HI, T_LO
from .video import work_size

CUDA_DIR = Path(__file__).resolve().parents[1] / "cuda"
STRICT = 0.2                                   # neighbour steps below this may be bridged by far pairs (see data.PairFrames)
T_STRONG = 8.0
DUP, UNDECIDED, WEAK, STRONG = range(4)
KINDS = ("dup", "undecided", "weak", "strong")
FORMATS = {"yuv420p": 0, "yuvj420p": 0, "yuv420p10le": 1, "nv12": 2, "p010le": 3}
_lib = None


def lib():
    """The kernel library (built on first use)."""
    global _lib
    if _lib is None:
        so, src = CUDA_DIR / "lib/libdd_ingest.so", CUDA_DIR / "ingest.cu"
        if not so.exists():
            subprocess.run([str(CUDA_DIR / "build.sh"), "ingest"], check=True)
        L = ctypes.CDLL(str(so))
        p, i, q = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
        L.dd_planes_to_pool.argtypes = [p, p, p, i, i, i, i, i, i, q, q, q, q, p, i, i, i, i, p, p]
        L.dd_pool_p8.argtypes = [p, i, i, i, i, i, p, p]
        L.dd_encode_labels.argtypes = [p, p, i, i, p, i, i, p, i, i, i, i, p, p]
        L.dd_far_labels.argtypes = [p, i, p, i, i, i, p]
        L.dd_consensus.argtypes = [p, p, i, i, i, i, p, p, p, p, p, p, p]
        L.dd_consensus_scratch.argtypes = [i, i, i, i]
        L.dd_consensus_scratch.restype = q
        for f in (L.dd_planes_to_pool, L.dd_pool_p8, L.dd_encode_labels, L.dd_far_labels, L.dd_consensus):
            f.restype = None
        _lib = L
    return _lib


def _stream(s=None) -> int:
    return (s or torch.cuda.current_stream()).cuda_stream


@dataclass(frozen=True)
class Layout:
    """Where the planes of a run lie: frame t starts at t*frame; offsets, pitches and strides in bytes."""
    h: int
    w: int
    fmt: int                                   # FORMATS
    pitch_y: int
    pitch_c: int
    off_u: int
    off_v: int                                 # ignored for the interleaved formats
    frame: int

    @staticmethod
    def make(h: int, w: int, pix_fmt: str = "yuv420p", align: int = 1) -> "Layout":
        """Y, U, V (or Y, UV) of one frame directly behind each other, rows padded to `align` bytes."""
        f = FORMATS[pix_fmt]
        bps, semi = (2 if f in (1, 3) else 1), f >= 2
        up = lambda n: -(-n // align) * align
        py, ch = up(w * bps), (h + 1) // 2
        pc = up((w + 1) // 2 * bps * (2 if semi else 1))
        return Layout(h, w, f, py, pc, py * h, py * h + pc * ch * (not semi), py * h + pc * ch * (1 if semi else 2))


def planes_to_pool(planes: torch.Tensor, lay: Layout, T: int, frames: torch.Tensor, slot0: int = 0, colorspace: int = 1, full_range: bool = False,
                   chroma_loc: int = 1, p8: torch.Tensor | None = None, stream=None):
    """planes: uint8 tensor on the GPU; frames: uint8 [cap,H,W,4]; colorspace: AVColorSpace of the frames (2 = untagged);
    chroma_loc: AVChromaLocation, only looked at for 10 bit (as swscale does)."""
    cap, H, W = frames.shape[:3]
    b = planes.data_ptr()
    lib().dd_planes_to_pool(b, b + lay.off_u, b + lay.off_v, lay.fmt | chroma_loc << 8, colorspace, int(full_range), T, lay.h, lay.w, lay.pitch_y, lay.pitch_c, lay.frame, lay.frame,
                            frames.data_ptr(), cap, slot0, H, W, p8.data_ptr() if p8 is not None else None, _stream(stream))


def consensus(frames: torch.Tensor, first, pairs: int, raw: bool = False, stream=None):
    """Consensus labels of E encodes: frame t of encode e is frames[first[e] + t], t = 0..pairs; frames: uint8 [cap,H,W,4] on the GPU.

    Returns (cells fp16 [P,3,h,w], strength fp16 [P,h,w]) = (labels.cell_maps, labels.final_maps), with raw=True also c8, lf, cc16.
    """
    E, P, (H, W), dev = len(first), pairs, frames.shape[1:3], frames.device
    h8, w8, gh, gw = -(-H // 8), -(-W // 8), -(-H // 16), -(-W // 16)
    lf = lambda n: (o - 1 if (o - 1) * 4 >= n else o) if (o := (n - 5) // 4 + 1) else 1
    cells = torch.empty(P, 3, h8 // 2, w8 // 2, dtype=torch.float16, device=dev)
    strength = torch.empty(P, h8 // 2, w8 // 2, dtype=torch.float16, device=dev)
    out = [torch.empty(P, *s, device=dev) for s in ((h8, w8), (lf(h8), lf(w8)), (gh, gw))] if raw else []
    scratch = torch.empty(lib().dd_consensus_scratch(E, P, H, W), dtype=torch.uint8, device=dev)
    lib().dd_consensus(frames.data_ptr(), (ctypes.c_int * E)(*[int(f) for f in first]), E, P, H, W, *([t.data_ptr() for t in out] or [None] * 3), cells.data_ptr(),
                       strength.data_ptr(), scratch.data_ptr(), _stream(stream))
    return (cells, strength, *out)


class Batch(NamedTuple):
    size: tuple[int, int]                      # working (H, W) of every frame in the batch
    desc: torch.Tensor                         # int32 [N,8] on the GPU: slot_a, slot_b, label_slot, flags, gap in frames, kind, 0, 0
    labels: torch.Tensor                       # fp16 [lcap, ceil(H/16), ceil(W/16)]
    frames: torch.Tensor                       # uint8 [cap,H,W,4]
    host: np.ndarray                           # the same descriptors on the host (valid until 32 batches later)


class _Ring:
    def __init__(self, H, W, cap, far_slots, K, device, guard):
        self.H, self.W, self.cap, self.K = H, W, cap, K
        self.gh, self.gw = -(-H // 16), -(-W // 16)
        self.frames = torch.zeros(cap, H, W, 4, dtype=torch.uint8, device=device)
        self.labels = torch.zeros(cap + far_slots, self.gh, self.gw, dtype=torch.float16, device=device)
        self.far_slots, self.far_at = far_slots, 0
        self.guard = min(guard, cap // 3)
        self.total = 0                         # frames ever added; frame g lives in slot g % cap
        self.since = 0                         # frames added since the newest event on the training stream
        self.rate = 0.0                        # recent supply, decides how often this size is drawn
        self.used_at = 0
        self.kind = np.full(cap, -1, np.int8)  # of the pair (slot-1, slot); -1: no usable pair
        self.g = np.full(cap, -1, np.int64)
        self.depth = np.zeros(cap, np.int32)   # how many more frames the reference may move back through strict duplicates
        self.uses = np.zeros(cap, np.float32)
        self.mx = np.zeros((cap, K), np.float32)     # mx[slot][k]: label maximum with the reference k frames further back

    def usable(self):
        low = self.total + self.guard - self.cap
        return (self.kind >= 0) & (self.g > low), low


class FramePool:
    def __init__(self, budget_gb: float = 8.0, shares: dict | None = None, other: float | None = None, mix=(0.5, 0.04, 0.28, 0.18), p_far: float = 0.3, far_depth: int = 24,
                 p_far_undecided: float = 0.15, p_swap: float = 0.5, p_flip: float = 0.5, max_run: int = 64, max_batch: int = 256, guard: int = 128, max_uses: int = 8, seed: int = 0,
                 device="cuda", stream=None):
        """shares: part of the budget per working size; any other size gets `other` of it (the least recently fed ring is dropped when the budget is used up).
        other: 0.05 with the default shares, 0 when shares are given: runs of a size without a ring are ignored and counted in `dropped`.
        mix: fractions of duplicate / undecided / weak (< 8 levels) / strong change pairs in a batch.
        p_far: share of the pairs whose reference is moved back by 1..far_depth extra frames, as far as the frames in between are strict duplicates."""
        self.budget, self.other = int(budget_gb * 2**30), other if other is not None else 0.05 if shares is None else 0.0
        self.dropped = 0                       # runs of sizes that have no ring
        self.shares = shares if shares is not None else {(540, 960): 0.65, (480, 854): 0.12, (360, 640): 0.08}
        self.mix = np.asarray(mix, np.float64) / sum(mix)
        self.p_far, self.K, self.p_far_undecided, self.p_swap, self.p_flip = p_far, min(far_depth, 31) + 1, p_far_undecided, p_swap, p_flip
        self.max_run, self.max_batch, self.guard, self.max_uses = max_run, max_batch, guard, max_uses
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device)
        self.stream = stream or torch.cuda.Stream(self.device)
        self.rings: dict[tuple[int, int], _Ring] = {}
        self.pending: deque = deque()
        self.train_event = None
        self.train_stream = None
        self.lock = threading.Lock()
        self.clock = 0
        self.staging = None                    # device copy of host planes; one is enough, the ingest stream runs in order
        self.p8 = self.mdev = self.scratch = self.mxdev = None
        self.free: list = []                   # pinned (master, maxima) buffers
        self.desc_host = [torch.empty(max_batch * 12, dtype=torch.int32, pin_memory=True) for _ in range(32)]
        self.desc_np = [t.numpy() for t in self.desc_host]
        self.desc_event = [None] * 32
        self.desc_dev = torch.empty(4, max_batch * 12, dtype=torch.int32, device=self.device)
        self.n_batches = 0
        lib()

    # ---- rings ----
    def _ring(self, H, W) -> _Ring | None:
        r = self.rings.get((H, W))
        if r is None:
            fixed = (H, W) in self.shares
            share = self.shares[(H, W)] if fixed else self.other
            far, map_bytes = 4 * self.max_batch, -(-H // 16) * -(-W // 16) * 2
            cap = int((share * self.budget - far * map_bytes) // (H * W * 4 + map_bytes))
            if cap < 3 * self.max_run:
                if fixed:
                    raise ValueError(f"{share * self.budget / 2**20:.0f} MB hold only {max(cap, 0)} frames of {W}x{H}, {3 * self.max_run} are needed: raise budget_gb or its share")
                return None
            if not fixed:
                extra = [k for k in self.rings if k not in self.shares]
                if extra and (len(extra) + 1) * self.other > 1 - sum(self.shares.values()) + 1e-9:
                    self._drop(min(extra, key=lambda k: self.rings[k].used_at))
            with torch.cuda.stream(self.stream):       # memory and zero fill belong to the ingest stream: on the training stream the fill could run after the first runs
                r = self.rings[(H, W)] = _Ring(H, W, cap, far, self.K, self.device, self.guard)
        return r

    def _drop(self, key):
        r = self.rings.pop(key)
        self.pending = deque(p for p in self.pending if p[1] is not r)
        for t in (r.frames, r.labels):
            t.record_stream(self.stream)
            if self.train_stream is not None:
                t.record_stream(self.train_stream)
        self._mark()

    def _mark(self):
        """Everything enqueued on the training stream so far must finish before the ingest stream overwrites frames."""
        if self.train_stream is not None:
            self.train_event = self.train_stream.record_event()
            for r in self.rings.values():
                r.since = 0

    def _fit(self, name, n, dtype):
        t = getattr(self, name)
        if t is None or t.numel() < n:
            if t is not None:
                t.record_stream(self.stream)
            with torch.cuda.stream(self.stream):       # not a block that queued training kernels still use
                t = torch.empty(int(n * 1.25), dtype=dtype, device=self.device)
            setattr(self, name, t)
        return t

    # ---- in ----
    def add_run(self, planes: torch.Tensor, master, lay: Layout, colorspace: int = 1, full_range: bool = False, warm: int = 3, wait=None, chroma_loc: int = 1):
        """T consecutive frames of one encode. planes: uint8, on the GPU or pinned; master: fp16 [T-1,mh,mw] strength maps of the pairs (frame t, t+1) on any grid,
        -1 where a pair has no label. The first `warm` pairs only feed the encode-aware state (0 at the start of a segment). wait: event the planes depend on.
        Returns an event: `planes` may be reused when it has completed."""
        master = np.asarray(master)
        P, mh, mw = master.shape
        T = P + 1
        if T > self.max_run:
            raise ValueError(f"run of {T} frames, max_run is {self.max_run}")
        H, W = work_size(lay.h, lay.w)
        G = -(-H // 16) * -(-W // 16)
        L, st = lib(), self.stream
        with self.lock:
            r = self._ring(H, W)
            self._poll()
            if r is None:
                self.dropped += 1
                return st.record_event()
            self.clock += 1
            r.used_at = self.clock
            if r.since + T > r.guard:
                self._mark()
            r.since += T
            g0, slot0 = r.total, r.total % r.cap
            r.total += T
            for o in self.rings.values():
                o.rate *= 0.98
            r.rate += T
            slots = (slot0 + np.arange(T)) % r.cap
            r.kind[slots] = -1
            host, hnp, mxh, mxnp = self.free.pop() if self.free else self._host()
            n = P * mh * mw
            if n > hnp.size:
                host = torch.empty(n, dtype=torch.float16, pin_memory=True)
                hnp = host.numpy()
            hnp[:n] = master.reshape(-1)
            p8 = self._fit("p8", P * -(-H // 8) * -(-W // 8), torch.float32)
            mdev = self._fit("mdev", n, torch.float16)
            scratch = self._fit("scratch", P * G, torch.float16)
            mxdev = self._fit("mxdev", self.max_run * self.K, torch.float32)
            size = T * lay.frame
            if not planes.is_cuda:
                self._fit("staging", size, torch.uint8)
            with torch.cuda.stream(st):
                if self.train_event is not None:
                    st.wait_event(self.train_event)
                if wait is not None:
                    st.wait_event(wait)
                if not planes.is_cuda:
                    planes = self.staging[:size].copy_(planes.view(-1)[:size], non_blocking=True)
                mdev[:n].copy_(host[:n], non_blocking=True)
                planes_to_pool(planes, lay, T, r.frames, slot0, colorspace, full_range, chroma_loc, p8, st)
                # the label of the pair (t, t+1) lives in the slot of frame t+1
                L.dd_encode_labels(p8.data_ptr(), mdev.data_ptr(), mh, mw, r.labels.data_ptr(), r.cap, (slot0 + 1) % r.cap, mxdev.data_ptr(), self.K, P, H, W,
                                   scratch.data_ptr(), st.cuda_stream)
                mxh[:P * self.K].copy_(mxdev[:P * self.K], non_blocking=True)
                ev = st.record_event()
            self.pending.append((ev, r, g0, P, warm, (host, hnp, mxh, mxnp)))
        return ev

    def _host(self):
        a = torch.empty(self.max_run * 34 * 81, dtype=torch.float16, pin_memory=True)
        b = torch.empty(self.max_run * self.K, dtype=torch.float32, pin_memory=True)
        return a, a.numpy(), b, b.numpy()

    def _poll(self):
        while self.pending and self.pending[0][0].query():
            _, r, g0, P, warm, buf = self.pending.popleft()
            mx = buf[3][:P * self.K].reshape(P, self.K)
            m = mx[:, 0]
            depth, run = [], 0
            for p, s in enumerate((m < STRICT) & (m >= 0)):
                depth.append(max(min(run, p - warm, self.K - 1), 0))
                run = run + 1 if s else 0
            kind = np.where(m < T_LO, DUP, np.where(m <= T_HI, UNDECIDED, np.where(m < T_STRONG, WEAK, STRONG)))
            kind[m < 0] = -1
            kind[:warm] = -1
            g = g0 + 1 + np.arange(P)
            keep = g > r.total - r.cap         # the ring may have moved past this run already
            s = (g % r.cap)[keep]
            r.kind[s], r.g[s], r.depth[s], r.mx[s], r.uses[s] = kind[keep], g[keep], np.asarray(depth)[keep], mx[keep], 0
            self.free.append(buf)

    # ---- out ----
    def available(self, size=None) -> int:
        """Usable pairs (of one size)."""
        with self.lock:
            self._poll()
            return sum(int(r.usable()[0].sum()) for k, r in self.rings.items() if size in (None, k))

    def stats(self) -> dict:
        with self.lock:
            self._poll()
            out = {}
            for k, r in self.rings.items():
                u = r.usable()[0]
                out[k] = dict(cap=r.cap, frames=min(r.total, r.cap), added=r.total, **{n: int((r.kind[u] == i).sum()) for i, n in enumerate(KINDS)},
                              far=int((r.depth[u] > 0).sum()), uses=float(r.uses[u].mean()) if u.any() else 0.0)
            return out

    def sample(self, batch: int, size: tuple[int, int] | None = None, min_pairs: int | None = None) -> Batch | None:
        """A balanced batch of one frame size (sizes are drawn in proportion to their recent supply), None while no ring holds min_pairs (default: batch) pairs.
        Must be called on the stream that will read the batch."""
        rng, N = self.rng, batch
        if N > self.max_batch:
            raise ValueError(f"batch {N} > max_batch {self.max_batch}")
        with self.lock:
            self._poll()
            self.train_stream = torch.cuda.current_stream(self.device)
            self._mark()
            need = N if min_pairs is None else min_pairs
            cand = []
            for k, r in self.rings.items():
                if size is None or k == size:
                    ok, low = r.usable()
                    if np.count_nonzero(ok) >= max(need, 1):
                        cand.append((r, ok, low))
            if not cand:
                return None
            rate = np.array([c[0].rate for c in cand]) + 1e-9
            r, ok, low = cand[rng.choice(len(cand), p=rate / rate.sum())] if len(cand) > 1 else cand[0]
            b = self._draw(r, ok, N)                         # slots of the later frame of every pair
            gb, kind, mx = r.g[b], r.kind[b], r.mx[b]
            # references further back: only through strict duplicates and only to frames that stay alive
            room = np.minimum(r.depth[b], gb - 1 - low).clip(0)
            far_ok = (room > 0) & ((mx[:, 0] < STRICT) | (kind >= WEAK)) & (rng.random(N) < self.p_far)
            d = np.where(far_ok, 1 + (rng.random(N) * room).astype(np.int64), 0)
            # keep far duplicates that are not provably duplicates (summed steps above T_LO) rare: shorten them otherwise
            cut = (d > 0) & (kind == DUP) & (mx[np.arange(N), d] >= T_LO) & (rng.random(N) >= self.p_far_undecided)
            if cut.any():
                d[cut] = ((mx[cut, 1:] < T_LO) & (np.arange(1, self.K) <= d[cut, None])).sum(1)
            far = np.flatnonzero(d)
            slot = self.n_batches % 32
            if self.desc_event[slot] is not None and not self.desc_event[slot].query():
                self.desc_event[slot].synchronize()          # 32 batches behind: the only place that can ever wait
            buf = self.desc_np[slot]
            desc = buf[:N * 8].reshape(N, 8)
            desc[:, 0] = (gb - 1 - d) % r.cap
            desc[:, 1] = b
            desc[:, 2] = b
            flags = np.zeros(N, np.int32)
            if r.W % 16 == 0:
                flags |= (rng.random(N) < self.p_flip).astype(np.int32)
            if r.H % 16 == 0:
                flags |= (rng.random(N) < self.p_flip).astype(np.int32) << 1
            desc[:, 3] = flags | (rng.random(N) < self.p_swap).astype(np.int32) << 2
            desc[:, 4], desc[:, 5], desc[:, 6:] = d + 1, kind, 0
            if len(far):
                dst = r.cap + (r.far_at + np.arange(len(far))) % r.far_slots
                r.far_at = (r.far_at + len(far)) % r.far_slots
                lst = buf[N * 8:N * 8 + len(far) * 4].reshape(-1, 4)
                lst[:, 0], lst[:, 1], lst[:, 2], lst[:, 3] = dst, b[far], d[far] + 1, 0
                desc[far, 2] = dst
            n = N * 8 + len(far) * 4
            dev = self.desc_dev[self.n_batches % 4]
            dev[:n].copy_(self.desc_host[slot][:n], non_blocking=True)
            if len(far):
                lib().dd_far_labels(r.labels.data_ptr(), r.cap, dev.data_ptr() + N * 32, len(far), r.gh, r.gw, self.train_stream.cuda_stream)
            self.desc_event[slot] = self.train_stream.record_event()
            self.n_batches += 1
            return Batch((r.H, r.W), dev[:N * 8].view(N, 8), r.labels, r.frames, desc)

    def _draw(self, r: _Ring, ok, N) -> np.ndarray:
        """N slots in the wanted mix, least used pairs first; a kind that is not in stock is replaced by the others."""
        rng = self.rng
        fresh = ok & (r.uses < self.max_uses)
        if np.count_nonzero(fresh) < N:
            fresh = ok
        lists = [np.flatnonzero(fresh & (r.kind == k)) for k in range(4)]
        w = self.mix * [len(l) > 0 for l in lists]
        if w.sum() == 0:
            w = np.array([len(l) > 0 for l in lists], float)
        want = w / w.sum() * N
        n = np.floor(want).astype(int)
        for k in rng.choice(4, N - n.sum(), p=(want - n) / (want - n).sum()) if N > n.sum() else ():
            n[k] += 1
        stock = np.array([len(l) for l in lists])            # a kind that is short gives its places to the others instead of repeating pairs
        extra = int(np.maximum(n - stock, 0).sum())
        n = np.minimum(n, stock)
        while extra and (n < stock).any():
            p = np.where(n < stock, w + 1e-9, 0)
            for k in rng.choice(4, extra, p=p / p.sum()):
                if n[k] < stock[k]:
                    n[k] += 1; extra -= 1
        n[stock.argmax()] += extra                           # fewer pairs than the batch needs
        out = []
        for l, m in zip(lists, n):
            while m > 0:
                take = l
                if m < len(l):
                    take = l[np.argpartition(r.uses[l] + rng.random(len(l), dtype=np.float32), m)[:m]]
                r.uses[take] += 1
                out.append(take)
                m -= len(take)
        b = np.concatenate(out)
        return b[rng.permutation(N)]


def materialize(b: Batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The batch as plain tensors with flips and swaps applied: a, b float [N,3,H,W] 0..255, labels float [N,gh,gw] (reference for the kernels, PyTorch training)."""
    d = b.desc.long()
    A, B, E = b.frames[d[:, 0]][..., :3].permute(0, 3, 1, 2).float(), b.frames[d[:, 1]][..., :3].permute(0, 3, 1, 2).float(), b.labels[d[:, 2]].float()
    fx, fy, sw = [(d[:, 3] >> k & 1).bool() for k in range(3)]
    f = lambda t, m, dim: torch.where(m.view(-1, *[1] * (t.dim() - 1)), t.flip(dim), t)
    A, B, E = [f(f(t, fx, -1), fy, -2) for t in (A, B, E)]
    s = sw.view(-1, 1, 1, 1)
    return torch.where(s, B, A), torch.where(s, A, B), E
