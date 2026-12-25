"""Training data input: a pool of C++ decoder threads (cuda/loader.cpp) that turns encodes into native YUV planes in pinned memory.

    ld = Loader(threads=22, nvdec=3)
    sched = Schedule(train_segments())            # picks random segment -> random encode -> random window, forever
    ld.start(sched)                               # feeder thread keeps the job queue full
    while training:
        for c in ld.poll(8, timeout=0.05):        # waits without holding the GIL
            seg, path = c.tag.seg, c.tag.path
            y, u, v = c.planes()                  # torch views (count, h, w) into the pinned arena, uint8 or uint16
            ... upload asynchronously ...
            c.release()                           # after the copy has finished

A chunk holds up to `chunk` consecutive frames n0 .. n0+count-1 of one file. Successive chunks of a job repeat the last
`overlap` frames, so every pair of neighbouring frames is inside one chunk, with `overlap` - 1 pairs of history before it;
c.fresh of the frames (the last ones) are new. The frame index rule is that of dedup/data.py Reader.
"""
from __future__ import annotations

import bisect
import ctypes as C
import json
import random
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CODECS = ("h264", "hevc", "vp9", "av1", "other")
ERRORS = {0: "ok", 1: "cannot open", 2: "no video stream", 3: "no decoder", 4: "unsupported pixel format", 5: "decoding error",
          6: "no frames in range", 7: "chunk larger than the arena", 8: "stopped"}


class CChunk(C.Structure):
    _fields_ = [("offset", C.c_int64), ("tag", C.c_int64), ("job", C.c_int64), ("frame_bytes", C.c_int32), ("n0", C.c_int32), ("count", C.c_int32),
                ("fresh", C.c_int32), ("width", C.c_int32), ("height", C.c_int32), ("bits", C.c_int32), ("codec", C.c_int32), ("colorspace", C.c_int32),
                ("range", C.c_int32), ("index", C.c_int32), ("last", C.c_int32), ("err", C.c_int32), ("hw", C.c_int32)]


class CStats(C.Structure):
    _fields_ = [(n, C.c_int64) for n in ("jobs", "decoded", "emitted", "bytes", "errors", "hw_jobs", "hw_decoded", "hw_emitted",
                                         "busy_us", "wait_us", "hw_busy_us", "hw_wait_us", "open_us", "hw_fallback",
                                         "read_us", "pack_us")]


class CInfo(C.Structure):
    _fields_ = [("fps", C.c_double)] + [(n, C.c_int32) for n in ("width", "height", "bits", "codec", "first", "frames", "n_key", "err", "colorspace", "range", "frame_kb")]


_lib = None


def lib():
    global _lib
    if _lib is None:
        L = C.CDLL(str(ROOT / "cuda/lib/libdd_loader.so"))            # CDLL releases the GIL during every call
        p, i, q = C.c_void_p, C.c_int, C.c_int64
        L.dd_loader_create.restype, L.dd_loader_create.argtypes = p, [p, q, i, i, i, i, i, i]
        L.dd_loader_destroy.restype, L.dd_loader_destroy.argtypes = None, [p]
        L.dd_loader_submit.restype, L.dd_loader_submit.argtypes = q, [p, C.c_char_p, i, i, i, q, C.c_float]
        L.dd_loader_poll.restype, L.dd_loader_poll.argtypes = i, [p, C.POINTER(CChunk), i, i]
        L.dd_loader_release.restype, L.dd_loader_release.argtypes = None, [p, q]
        L.dd_loader_wait_room.restype, L.dd_loader_wait_room.argtypes = i, [p, i, i]
        L.dd_loader_ready.restype, L.dd_loader_ready.argtypes = i, [p]
        L.dd_loader_in_use.restype, L.dd_loader_in_use.argtypes = q, [p]
        L.dd_loader_hw_failed.restype, L.dd_loader_hw_failed.argtypes = i, [p]
        L.dd_loader_stats.restype, L.dd_loader_stats.argtypes = None, [p, C.POINTER(CStats)]
        L.dd_probe.restype, L.dd_probe.argtypes = i, [C.c_char_p, C.POINTER(CInfo), C.POINTER(C.c_int32), i]
        _lib = L
    return _lib


class Info:
    """Size, frame rate and keyframe indices (without the segment offset) of a file."""
    __slots__ = ("fps", "width", "height", "bits", "codec", "keys", "frames", "err", "kb")

    def __init__(self, path):
        o, k = CInfo(), (C.c_int32 * 4096)()
        self.err = lib().dd_probe(str(path).encode(), C.byref(o), k, 4096)
        self.fps, self.width, self.height, self.bits, self.codec, self.frames = o.fps, o.width, o.height, o.bits, CODECS[o.codec], o.frames
        self.kb = o.frame_kb / 16                                          # kB per coded frame
        self.keys = list(k[:min(o.n_key, 4096)])


class Job:
    """One decoding task: frames n0 .. n0+T-1 of path; index offset as in Reader (round(t0 * fps) for re_ files, else 0)."""
    __slots__ = ("path", "seg", "n0", "T", "offset", "cost", "info")

    def __init__(self, path, n0, T, offset=0, seg=None, cost=0.0, info=None):
        self.path, self.n0, self.T, self.offset, self.seg, self.cost, self.info = str(path), int(n0), int(T), int(offset), seg, cost, info


class Chunk:
    """A run of consecutive frames in the arena. count == 0 only reports the end of a job (see err)."""
    __slots__ = ("_ld", "tag", "job", "offset", "frame_bytes", "n0", "count", "fresh", "width", "height", "bits", "codec", "colorspace", "range",
                 "index", "last", "err", "hw")

    def __init__(self, ld, c):
        self._ld = ld
        for n, _ in CChunk._fields_:
            setattr(self, n, getattr(c, n))
        self.tag = ld._jobs.pop(c.tag, None) if c.last else ld._jobs.get(c.tag)          # the Job

    @property
    def nbytes(self):
        return self.count * self.frame_bytes

    @property
    def ptr(self):
        """Host address of the first frame; frame k starts at ptr + k * frame_bytes: Y (w*h), U, V ((w+1)//2 * (h+1)//2) samples."""
        return self._ld.base + self.offset

    def tensor(self):
        """(count, frame_bytes) uint8 view of the packed frames."""
        return self._ld.arena[self.offset:self.offset + self.nbytes].view(self.count, self.frame_bytes)

    def planes(self):
        """(Y, U, V) views, each (count, h, w), uint8 or uint16. They are strided: a frame's three planes follow each other."""
        x = self.tensor()
        if self.bits > 8:
            x = x.view(torch.uint16)
        w, h, cw, ch = self.width, self.height, (self.width + 1) // 2, (self.height + 1) // 2
        a, b = w * h, w * h + cw * ch
        return x[:, :a].view(-1, h, w), x[:, a:b].view(-1, ch, cw), x[:, b:].view(-1, ch, cw)

    def release(self):
        if self.count and self.offset >= 0:
            self._ld._release(self.offset)
        self.offset = -1


class Loader:
    """threads: CPU decoder threads (one file each). nvdec: extra workers that decode the most expensive pending jobs on the GPU's
    video engine. nice: priority of the threads, so that the training process stays responsive. bytes: size of the pinned arena; decoding pauses
    while it is full. One 28-frame 1080p chunk takes 87 MB (10 bit: 174 MB)."""

    def __init__(self, threads=22, nvdec=0, nice=0, chunk=28, overlap=4, bytes=3 << 30, pin=True, device=0, depth=None):
        self.arena = torch.empty(int(bytes), dtype=torch.uint8, pin_memory=pin)
        self.base = self.arena.data_ptr()
        self.threads, self.nvdec, self.chunk, self.overlap = threads, nvdec, chunk, overlap
        self.depth = depth or threads + 16 * nvdec + 4                    # waiting jobs; NVDEC workers choose among them
        self._L = lib()
        self._h = self._L.dd_loader_create(self.base, int(bytes), threads, nvdec, nice, chunk, overlap, device)
        self._jobs, self._n, self._lock = {}, 0, threading.Lock()
        self._buf = (CChunk * 256)()
        self._stop, self._feeder, self.feeder_error = False, None, None
        self._schedule, self.errors = None, []                             # errors: [(path, reason)] of failed jobs

    def submit(self, job: Job) -> int:
        with self._lock:
            tag = self._n; self._n += 1
        self._jobs[tag] = job
        self._L.dd_loader_submit(self._h, job.path.encode(), job.n0, job.T, job.offset, tag, float(job.cost))
        return tag

    def poll(self, max=16, timeout=0.0) -> list[Chunk]:
        """Finished chunks (possibly none); waits up to `timeout` seconds for the first one."""
        if self.feeder_error is not None:
            raise RuntimeError("schedule failed") from self.feeder_error
        k = self._L.dd_loader_poll(self._h, self._buf, min(max, 256), int(timeout * 1000))
        out = [Chunk(self, self._buf[i]) for i in range(k)]
        for c in out:
            if c.err and c.err != 8 and c.tag is not None:                  # a file that fails once is not picked again
                self.errors.append((c.tag.path, ERRORS[c.err]))
                if self._schedule is not None:
                    self._schedule.drop(c.tag.path, ERRORS[c.err])
        return out

    def _release(self, offset):
        if self._h:
            self._L.dd_loader_release(self._h, offset)

    def start(self, schedule):
        """Feed jobs from schedule.next() in a background thread, keeping `depth` jobs waiting."""
        self._schedule = schedule if hasattr(schedule, "drop") else None

        def feed():
            try:
                while not self._stop:
                    k = self._L.dd_loader_wait_room(self._h, self.depth, 100)
                    while k < self.depth and not self._stop:
                        self.submit(schedule.next()); k += 1
            except BaseException as e:                                     # surfaces in poll()
                self.feeder_error = e
        self._feeder = threading.Thread(target=feed, name="dd-feeder", daemon=True)
        self._feeder.start()
        return self

    @property
    def pending(self):
        """Jobs submitted whose last chunk has not been polled yet."""
        return len(self._jobs)

    def ready(self):
        return self._L.dd_loader_ready(self._h)

    def in_use(self):
        """Arena bytes that are being filled, waiting in the queue or not released yet."""
        return self._L.dd_loader_in_use(self._h)

    def stats(self) -> dict:
        s = CStats(); self._L.dd_loader_stats(self._h, C.byref(s))
        return {n: getattr(s, n) for n, _ in CStats._fields_} | {"hw_failed": self._L.dd_loader_hw_failed(self._h)}

    def close(self):
        """Stops all threads (they finish the frame they are working on). Chunks become invalid."""
        self._stop = True
        if self._feeder:
            self._feeder.join(); self._feeder = None
        if self._h:
            self._L.dd_loader_destroy(self._h); self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ---- what to decode ----------------------------------------------------------------------------------------
def segment_dirs(root=ROOT / "data", split="train") -> list[Path]:
    """Labelled segments of one split under <root>/seg (root: data or data/v3)."""
    out = []
    for v in json.load(open(Path(root) / "meta/videos.json")):
        if v.get("split") == split and v.get("era") != "pre2000":
            out += [s for s in sorted((Path(root) / "seg" / v["id"]).glob("s*")) if (s / "consensus.npz").exists()]
    return out


# milliseconds of one CPU thread per megapixel and per kB of bitstream (tests/test_loader.py --costs 0, loaded machine)
CPU_MS = {"h264": (2.0, 0.08), "hevc": (2.4, 0.12), "vp9": (1.4, 0.15), "av1": (2.6, 0.12)}


def cpu_cost(i: Info) -> float:
    """Estimated CPU time per frame in ms; negative for files the NVDEC of an RTX 30 cannot decode (10 bit H.264)."""
    a, b = CPU_MS[i.codec]
    c = a * i.width * i.height / 1e6 * (1.6 if i.bits > 8 else 1.0) + b * i.kb
    return -c if i.codec == "h264" and i.bits > 8 else c


class Schedule:
    """Endless random jobs: segment uniform, encode by weight, window uniform over the labelled frames.

    A decoder has to start at a keyframe, and a window of T frames at a random place wastes the frames before it (a third of all
    decoding for T = 96 on our files). So nothing is skipped: a random frame s is drawn, and the job runs from the keyframe
    before s to s + run. Every decoded frame inside the labelled range is delivered; 2 to 4 % of the decoding is still lost to
    reordering delays. Jobs are run + (distance to the keyframe) long, 100 frames on average with run = 48. Coverage is even along a segment;
    frames more than 100 behind their keyframe (long groups of pictures) come up 0.4 to 0.7 times as often as the others.
    """

    def __init__(self, segments, run=48, seed=0, re_weight=1.0, encodes=None, rescan=60.0, warm=4, max_T=300, chunk=28, overlap=4):
        self.run, self.re_weight, self.rescan, self.warm, self.max_T, self.chunk, self.overlap = run, re_weight, rescan, warm, max_T, chunk, overlap
        self.encodes = encodes                                           # optional filter: encodes(path) -> bool
        self.rng = random.Random(seed)
        self._lock = threading.Lock()
        self.segments, self._seen = [], set()
        self._cache, self._info = {}, {}
        self.bad, self.failures = {}, {}                                 # path -> reason, never picked again; segment -> unreadable labels
        self.add(segments)

    def add(self, segments):
        """Segments may be added at any time, also while a loader is running."""
        with self._lock:
            for s in segments:
                s = Path(s)
                if s not in self._seen:
                    self._seen.add(s); self.segments.append(s)

    def drop(self, path, reason):
        self.bad[path] = reason
        print(f"not used any more: {path} ({reason})", flush=True)
        for seg, e in list(self._cache.items()):
            if str(seg) == str(Path(path).parent):
                self._cache[seg] = ([f for f in e[0] if f[0] != path], *e[1:])

    def _segment(self, seg):
        """(files, first, last, t0); the directory is listed again every `rescan` seconds."""
        e = self._cache.get(seg)
        t = time.monotonic()
        if e is not None and t - e[4] < self.rescan:
            return e
        if e is None:
            with np.load(seg / "consensus.npz") as z:
                idx = z["idx"]
            rng = int(idx[0]) - 1, int(idx[-1])
            t0 = json.load(open(seg.parent / "meta.json"))["segments"][int(seg.name[1:])][0]
        else:
            rng, t0 = (e[1], e[2]), e[3]
        done = set()                                                     # re-encodes are listed in re.json once they are complete
        try:
            done = set(json.load(open(seg / "re.json")))
        except (OSError, ValueError):
            pass
        files = []
        for f in sorted(seg.glob("*.mkv")):
            r = f.name.startswith("re_")
            if (r and f.stem[3:] not in done) or str(f) in self.bad or (self.encodes and not self.encodes(f)):
                continue
            files.append((str(f), r))
        e = self._cache[seg] = (files, *rng, t0, t)
        return e

    def next(self) -> Job:
        for _ in range(1000):
            seg = self.rng.choice(self.segments)
            try:
                files, first, last, t0, _ = self._segment(seg)
            except (OSError, ValueError, KeyError, zipfile.BadZipFile):      # labels or metadata still being written: try again later
                self.failures[seg] = self.failures.get(seg, 0) + 1
                continue
            if not files:
                continue
            path, r = self.rng.choices(files, [self.re_weight if r else 1.0 for _, r in files])[0]
            j = self.window(seg, path, first, last, t0 if r else None)
            if j is not None:
                return j
        raise RuntimeError("no usable encodes")

    def window(self, seg, path, first, last, t0):
        info = self._info.get(path)
        if info is None:
            info = self._info[path] = Info(path)
        if info.err or info.codec == "other" or info.bits == 0:
            self.drop(path, ERRORS.get(info.err) if info.err else "unsupported format")
            return None
        off = int(round(t0 * info.fps)) if t0 is not None else 0
        s = max(first, self.rng.randint(first - self.run // 3, max(first, last - 12)))      # the margins make up for the ends being in fewer windows
        k = bisect.bisect_right(info.keys, s - off) - 1
        start = max(first, (info.keys[k] if k >= 0 else info.keys[0] if info.keys else 0) + off)
        # whole chunks only: the first one has `chunk` new frames, the others chunk - overlap
        step = self.chunk - self.overlap
        m = max(1, -(-(s + self.run - start - self.overlap) // step))
        T = min(self.overlap + m * step, self.max_T, last - start + 1)
        if T < 2:
            return None
        return Job(path, start, T, off, seg, cpu_cost(info), info)
