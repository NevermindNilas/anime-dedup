"""Decoder pool against PyAV: planes and frame indices must be bit-exact.

    python tests/test_loader.py [test name ...]         correctness (needs data/seg; the NVDEC part needs a GPU); pytest works too
    python tests/test_loader.py --bench 8,16,22 [--nvdec 3] [--seconds 20]    sustained frames/s on the real mix of encodes
    python tests/test_loader.py --costs 0,1             cost of a frame per codec and size, CPU thread (0) and NVDEC (1)
"""
import glob
import os
import random
import re
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.data import Reader, encodes_of
from dedup.loader import Info, Job, Loader, Schedule, segment_dirs
from dedup.video import stream_fps

ROOT = Path(__file__).resolve().parents[1]


def reference(path, offset, n0, T, limit=None):
    """{index: packed planes} by decoding the file from its first frame with PyAV, index rule of dedup/data.py Reader."""
    c = av.open(str(path)); s = c.streams.video[0]
    s.codec_context.thread_type = "AUTO"; s.codec_context.thread_count = 4
    fps, tb = stream_fps(s), float(s.time_base)
    out = {}
    for f in c.decode(s):
        if f.pts is None:
            continue
        n = int(round(f.pts * tb * fps)) + offset
        if n >= n0 + T:
            break
        if n < n0:
            continue
        bps = 2 if f.format.name.endswith("10le") else 1
        parts = []
        for p in f.planes:
            w = p.width * bps
            parts.append(np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[:p.height, :w].tobytes())
        out[n] = b"".join(parts)
    c.close()
    return out


def run_jobs(ld, jobs, timeout=60):
    """{tag: ([(n, bytes)...] of fresh frames, chunks meta, err)}"""
    tags = {ld.submit(j): j for j in jobs}
    res = {t: ([], [], 0) for t in tags}
    left, t0, prev = set(tags), time.time(), {}
    while left:
        assert time.time() - t0 < timeout, "loader stalled"
        for c in ld.poll(8, 0.2):
            t = next(t for t, j in tags.items() if j is c.tag)
            fr, meta, _ = res[t]
            data = [bytes(x.numpy().tobytes()) for x in c.tensor()] if c.count else []
            old = c.count - c.fresh
            for k in range(old):                                      # the overlap repeats the previous chunk's tail
                assert (c.n0 + k, data[k]) == prev[t][len(prev[t]) - old + k]
            frames = [(c.n0 + k, d) for k, d in enumerate(data)]
            prev[t] = frames
            fr += frames[old:]
            meta.append((c.n0, c.count, c.fresh, c.last, c.err, c.width, c.height, c.bits, c.codec, c.hw))
            res[t] = (fr, meta, c.err or res[t][2])
            if c.last:
                left.discard(t)
            c.release()
    assert ld.pending == 0
    return [res[t] for t in tags]


def pick_files(seed=0, per_kind=2):
    """Real encodes: `per_kind` of every (codec, bit depth, re-encode or not)."""
    rng = random.Random(seed)
    segs = sorted(ROOT.glob("data/seg/*/s*")); rng.shuffle(segs)
    kinds, out = {}, []
    for s in segs[:40]:
        try:
            encs, t0 = encodes_of(s)
        except (OSError, ValueError):
            continue
        rng.shuffle(encs)
        for f, flag in encs:
            i = Info(f)
            if i.err:
                continue
            k = (i.codec, i.bits, flag, i.height >= 720)
            if kinds.get(k, 0) < per_kind:
                kinds[k] = kinds.get(k, 0) + 1
                out.append((f, int(round(t0 * i.fps)) if flag == -1 else 0, i, k))
    return out


def check_exact(nvdec, per_kind, seed):
    rng = random.Random(seed)
    files = pick_files(seed, per_kind)
    have = {(k[0], k[1]) for *_, k in files}
    assert {("h264", 8), ("h264", 10), ("hevc", 8), ("hevc", 10), ("vp9", 8), ("av1", 8)} <= have, have
    jobs = []
    for f, off, i, _ in files:
        first = i.keys[0] + off
        n0 = first + rng.randrange(0, max(1, min(i.frames, 700) - 60)) if rng.random() < 0.8 else first
        if rng.random() < 0.4:                                          # start exactly on a keyframe, as Schedule does
            n0 = rng.choice(i.keys) + off
        jobs.append(Job(f, n0, rng.randint(20, 60), off))              # NVDEC has no 10 bit H.264: falls back to software
    with Loader(threads=0 if nvdec else 4, nvdec=2 if nvdec else 0, nice=0, chunk=16, overlap=3, bytes=700 << 20, pin=bool(nvdec)) as ld:
        res = run_jobs(ld, jobs)
        st = ld.stats()
        assert st["hw_fallback"] == sum(nvdec and k[:2] == ("h264", 10) for *_, k in files) and (st["hw_emitted"] > 0) == nvdec
    nf = 0
    for j, (frames, meta, err), (_, _, info, k) in zip(jobs, res, files):
        ref = reference(j.path, j.offset, j.n0, j.T)
        got = dict(frames)
        assert len(got) == len(frames)
        assert sorted(got) == sorted(ref), (j.path, j.n0, j.T, sorted(set(ref) ^ set(got))[:5], meta)
        bad = [n for n in ref if ref[n] != got[n]]
        assert not bad, (j.path, k, "planes differ", bad[:5])
        assert err == 0 or not ref
        assert all(m[9] == (nvdec and k[:2] != ("h264", 10)) for m in meta)
        for n0, cnt, *_ in meta:
            assert all(n in ref for n in range(n0, n0 + cnt))
        nf += len(ref)
        assert all(m[8] == ("h264", "hevc", "vp9", "av1").index(info.codec) for m in meta)
    print(f"{len(jobs)} jobs, {nf} frames identical, kinds {sorted({k for *_, k in files}, key=str)}")


def test_exact_cpu():
    check_exact(False, 2, 0)


def test_exact_nvdec():
    if torch.cuda.is_available():
        check_exact(True, 1, 1)


def test_same_indices_as_reader():
    """dedup/data.py Reader, started at the same index, yields the same frame numbers and pictures."""
    from dedup.video import to_work_u8
    for f, off, i, k in pick_files(7, 1)[:8]:
        seg = Path(f).parent
        _, t0 = encodes_of(seg)
        n0 = i.keys[0] + off + min(200, i.frames // 2)
        rd = Reader(f, t0 if off else None, n0)
        want = [next(rd) for _ in range(6)]; rd.close()
        with Loader(threads=1, chunk=16, bytes=400 << 20, pin=False) as ld:
            got = run_jobs(ld, [Job(f, n0, want[-1][0] - n0 + 1, off)])[0][0]
        assert [n for n, _ in want] == [n for n, _ in got], (f, n0)
        h, w = i.height, i.width
        for (_, rgb), (_, d) in zip(want, got):
            fr = av.VideoFrame(w, h, "yuv420p" if i.bits == 8 else "yuv420p10le"); fr.colorspace, fr.color_range = 1, 1
            pos = 0
            for p in fr.planes:
                b = p.width * (1 if i.bits == 8 else 2); buf = np.zeros((p.buffer_size // p.line_size, p.line_size), np.uint8)
                buf[:p.height, :b] = np.frombuffer(d, np.uint8, b * p.height, pos).reshape(p.height, b); pos += b * p.height
                p.update(buf.tobytes())
            assert (to_work_u8(fr.to_ndarray(format="rgb24")) == rgb.permute(1, 2, 0).numpy()).all(), f


def test_schedule_survives_bad_files(tmp_path):
    """Broken encodes, unfinished re-encodes and half written labels must not stop training."""
    import json
    seg = tmp_path / "vid" / "s0"; seg.mkdir(parents=True); half = tmp_path / "vid" / "s1"; half.mkdir()
    (tmp_path / "vid/meta.json").write_text(json.dumps(dict(segments=[[0.0, 4.0], [4.0, 8.0]])))
    np.savez(seg / "consensus.npz", idx=np.arange(1, 90)); (half / "consensus.npz").write_bytes(b"PK half")
    synth(seg / "134.mkv", range(96)); synth(seg / "re_a.mkv", range(96)); synth(seg / "re_unfinished.mkv", range(96)); synth(seg / "135.mkv", range(20), fmt="yuv444p")
    (seg / "136.mkv").write_bytes(b"garbage" * 1000); (seg / "re.json").write_text('{"a": {}}')
    s = Schedule([seg, half], seed=1)
    with Loader(threads=2, bytes=64 << 20, pin=False).start(s) as ld:
        seen, t0 = set(), time.time()
        while time.time() - t0 < 1.5:
            for c in ld.poll(8, 0.05):
                assert c.err == 0, (c.tag.path, c.err)
                seen.add(Path(c.tag.path).name); c.release()
    assert seen == {"134.mkv", "re_a.mkv"} and {Path(p).name for p in s.bad} == {"135.mkv", "136.mkv"} and s.failures


def test_reference_detects_errors():
    """The comparison itself must fail when a plane or an index is wrong."""
    f, off, i, _ = pick_files(3, 1)[0]
    n0 = i.keys[0] + off + 5
    a, b = reference(f, off, n0, 8), reference(f, off + 1, n0, 8)
    assert sorted(a) == sorted(b) and any(a[n] != b[n] for n in a)


def synth(path, frames, w=320, h=240, fmt="yuv420p", codec="libx264", fps=Fraction(24000, 1001), opts=None):
    """Small file whose frame n has luma derived from n; frames: list of pts numbers."""
    c = av.open(str(path), "w"); s = c.add_stream(codec, rate=fps); s.width, s.height, s.pix_fmt = w, h, fmt
    s.options = dict(opts or {"crf": "10", "g": "12"})
    s.codec_context.time_base = 1 / fps
    yy, xx = np.mgrid[:h, :w]
    for n in frames:
        img = np.stack([(xx + 3 * n) % 256, (yy + 5 * n) % 256, (xx + yy + n) % 256], -1).astype(np.uint8)
        f = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format=fmt); f.pts = n; f.time_base = 1 / fps
        for p in s.encode(f):
            c.mux(p)
    for p in s.encode(None):
        c.mux(p)
    c.close()


def test_gaps_and_ends(tmp_path):
    p = tmp_path / "gap.mkv"
    keep = [n for n in range(100) if n not in (37, 60, 61)]
    synth(p, keep)
    with Loader(threads=2, chunk=16, overlap=3, bytes=64 << 20, pin=False) as ld:
        (fr, meta, err), (fr2, meta2, err2), (fr3, meta3, err3) = run_jobs(ld, [Job(p, 5, 90), Job(p, 80, 60), Job(p, 500, 20)])
    ref = reference(p, 0, 0, 1000)
    assert [n for n, _ in fr] == [n for n in keep if 5 <= n < 95] and all(ref[n] == d for n, d in fr) and err == 0
    for n0, cnt, *_ in meta:                                             # no chunk crosses a gap
        assert not {37, 60, 61} & set(range(n0, n0 + cnt))
    assert sum(m[3] for m in meta) == 1 and meta[-1][3] == 1
    assert [n for n, _ in fr2] == list(range(80, 100)) and meta2[-1][3] == 1
    assert fr3 == [] and err3 == 6


def test_odd_sizes(tmp_path):
    for a in [(853, 481, "yuv420p"), (321, 179, "yuv420p10le"), (960, 402, "yuv420p")]:
        odd_size(tmp_path, *a)


def odd_size(tmp_path, w, h, fmt):
    """Odd sizes cannot be coded by x264 in 4:2:0; VP9 can."""
    p = tmp_path / "odd.mkv"
    raw = tmp_path / "raw.yuv"
    bps = 2 if "10" in fmt else 1
    n = 20
    rng = np.random.default_rng(0)
    fb = w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2)
    raw.write_bytes(rng.integers(0, 1024 if bps == 2 else 256, n * fb, dtype=np.uint16 if bps == 2 else np.uint8).tobytes())
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", fmt, "-s", f"{w}x{h}", "-r", "24", "-i", str(raw), "-c:v", "libvpx-vp9", "-cpu-used", "8", "-b:v", "0", "-crf", "40"]
    subprocess.run(cmd + (["-profile:v", "2"] if bps == 2 else []) + [str(p)], check=True)
    with Loader(threads=1, chunk=8, overlap=2, bytes=64 << 20, pin=False) as ld:
        fr, meta, err = run_jobs(ld, [Job(p, 3, 17)])[0]
    ref = reference(p, 0, 3, 17)
    assert len(ref) == 17 and dict(fr) == ref and err == 0
    assert meta[0][5:8] == (w, h, 10 if bps == 2 else 8) and all(len(d) == fb * bps for _, d in fr)


def test_errors(tmp_path):
    good, cut, bad, f444 = tmp_path / "good.mkv", tmp_path / "cut.mkv", tmp_path / "bad.mkv", tmp_path / "444.mkv"
    synth(good, range(60)); d = good.read_bytes(); cut.write_bytes(d[:len(d) // 2]); bad.write_bytes(b"not a video" * 100)
    synth(f444, range(20), fmt="yuv444p")
    with Loader(threads=3, chunk=16, overlap=0, bytes=64 << 20, pin=False) as ld:
        r = run_jobs(ld, [Job(tmp_path / "none.mkv", 0, 10), Job(bad, 0, 10), Job(f444, 0, 10), Job(cut, 0, 60), Job(good, 0, 60)])
        assert [x[2] for x in r[:3]] == [1, 1, 4], [x[2] for x in r]
        ref = reference(cut, 0, 0, 60)
        assert 0 < len(ref) < 60 and dict(r[3][0]) == ref                 # a truncated file yields what is left of it
        assert len(r[4][0]) == 60
        assert ld.in_use() == 0


def test_small_arena_slow_consumer(tmp_path):
    """Many threads, room for few chunks, a consumer that holds chunks back: nothing may stall or be lost."""
    p = tmp_path / "v.mkv"; synth(p, range(100))
    fb = 320 * 240 * 3 // 2
    with Loader(threads=8, chunk=16, overlap=4, bytes=fb * 16 * 3 + 8192 * 3, pin=False) as ld:
        for _ in range(30):
            ld.submit(Job(p, 10, 64))
        held, done, frames, t0 = [], 0, 0, time.time()
        while done < 30:
            assert time.time() - t0 < 30, "stalled"
            for c in ld.poll(4, 0.05):
                frames += c.fresh; done += c.last; held.append(c)
            if len(held) >= 2 or (held and random.random() < 0.5):
                held.pop(0).release()
        for c in held:
            c.release()
        assert frames == 30 * 64 and ld.in_use() == 0


def test_close_while_busy():
    segs = segment_dirs()[:20]
    ld = Loader(threads=6, bytes=200 << 20, pin=False).start(Schedule(segs, seed=1))
    time.sleep(0.5)
    t = time.time(); ld.close()
    assert time.time() - t < 3


def test_schedule():
    segs = segment_dirs()[:30]
    s = Schedule(segs, seed=5)
    seen = set()
    for _ in range(300):
        j = s.next()
        _, first, last, *_ = s._cache[j.seg]
        assert first <= j.n0 and j.n0 + j.T - 1 <= last and j.T >= 2
        assert (j.n0 - j.offset in j.info.keys) or j.n0 == first
        seen.add((j.info.codec, j.info.bits))
    assert len(seen) >= 5


# ---- measurements ---------------------------------------------------------------------------------------------
def bench(threads, nvdec, seconds, segs, nice, warm=4.0, bytes_=3 << 30):
    with Loader(threads=threads, nvdec=nvdec, nice=nice, bytes=bytes_, pin=True) as ld:
        ld.start(Schedule(segs, seed=int(time.time())))
        def drain(sec):
            t0 = time.time(); fresh = pairs = mb = 0
            while time.time() - t0 < sec:
                for c in ld.poll(16, 0.05):
                    fresh += c.fresh; pairs += max(0, c.count - 4 if c.count else 0); mb += c.nbytes; c.release()
            return fresh, pairs, mb, time.time() - t0
        drain(warm); a = ld.stats(); cpu0 = os.times(); la = os.getloadavg()[0]
        fresh, pairs, mb, dt = drain(seconds); b = ld.stats(); cpu1 = os.times()
    d = {k: b[k] - a[k] for k in b}
    pc = lambda k: f"{100 * d[k] / max(d['busy_us'] + d['hw_busy_us'], 1):.1f}%"
    dec, em = d["decoded"] + d["hw_decoded"], d["emitted"] + d["hw_emitted"]
    print(f"threads {threads:2d} nvdec {nvdec}: {fresh / dt:7.0f} frames/s  {pairs / dt:7.0f} pairs/s  {mb / dt / 1e9:.2f} GB/s  wasted {100 * (1 - em / max(dec, 1)):.1f}%  "
          f"nvdec share {100 * d['hw_emitted'] / max(em, 1):.0f}% ({d['hw_emitted'] / dt:.0f} f/s)  waiting {100 * d['wait_us'] / max(d['busy_us'], 1):.1f}%  opening {pc('open_us')} reading {pc('read_us')} copying {pc('pack_us')}  "
          f"cpu {(cpu1.user - cpu0.user) / dt:.1f} user + {(cpu1.system - cpu0.system) / dt:.1f} sys cores  errors {d['errors']}  load {la:.0f}", flush=True)
    return fresh / dt


def costs(hws, per=4, frames=100):
    files = pick_files(11, per)
    groups = {}
    for f, off, i, k in files:
        groups.setdefault((i.codec, i.bits, i.height), []).append((f, off, i))
    for k in sorted(groups):
        g = groups[k][:per]
        line = f"{k}: {len(g)} files"
        kb = np.mean([Path(f).stat().st_size / max(i.frames, 1) for f, _, i in g]) / 1e3
        for hw in hws:
            if hw and k[:2] == ("h264", 10):
                continue
            with Loader(threads=1 - hw, nvdec=hw, nice=0, bytes=600 << 20, pin=True) as ld:
                ld.submit(Job(g[0][0], g[0][2].keys[0] + g[0][1], 5, g[0][1])); n = 0
                while n < 1:
                    n += sum(c.last + 0 * (c.release() or 0) for c in ld.poll(8, 0.1))
                a = ld.stats(); n = 0
                for f, off, i in g:
                    ld.submit(Job(f, i.keys[0] + off, frames, off))
                while n < len(g):
                    n += sum(c.last + 0 * (c.release() or 0) for c in ld.poll(8, 0.1))
                s = ld.stats()
            p = "hw_" if hw else ""
            line += f"  {'nvdec' if hw else 'cpu'} {(s[p + 'busy_us'] - a[p + 'busy_us']) / 1e3 / max(1, s[p + 'emitted'] - a[p + 'emitted']):.2f} ms/frame"
        print(line, f" {kb:.0f} kB/frame", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=""); ap.add_argument("--nvdec", default="0"); ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--nice", type=int, default=0); ap.add_argument("--costs", default="", help="0: CPU thread, 1: NVDEC, 0,1: both"); ap.add_argument("tests", nargs="*")
    a = ap.parse_args()
    if not (a.costs or a.bench):
        import inspect, tempfile, traceback
        bad = 0
        for name, fn in [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and (not a.tests or n in a.tests)]:
            t = time.time()
            with tempfile.TemporaryDirectory() as d:
                try:
                    fn(*([Path(d)] if inspect.signature(fn).parameters else [])); print(f"ok    {name} {time.time() - t:.1f}s", flush=True)
                except Exception:
                    bad += 1; traceback.print_exc(); print(f"FAIL  {name}", flush=True)
        sys.exit(bad)
    if a.costs:
        costs([int(x) for x in a.costs.split(",")])
    if a.bench:
        segs = segment_dirs()
        from dedup.gpu_gate import Slice
        for hw in map(int, a.nvdec.split(",")):
            for t in map(int, a.bench.split(",")):
                sl = Slice()
                if hw:
                    torch.zeros(1).cuda(); sl.acquire()                    # numbers with NVDEC are only valid while nobody else uses the GPU
                bench(t, hw, a.seconds, segs, a.nice, warm=3.0)
                sl.release()
