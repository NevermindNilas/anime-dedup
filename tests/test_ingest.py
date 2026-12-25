"""cuda/ingest.cu and dedup/pool.py against the CPU pipeline they replace (PyAV/swscale, dedup.video, labels, consensus, data.PairFrames).

python tests/test_ingest.py [--bench] [--real]      --real: also decode files of data/seg    --bench: throughput (takes the GPU lock)
"""
import json
import random
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup import pool as dp
from dedup.consensus import pair_stats
from dedup.labels import EncodeAware, cell_maps, encode_rms, final_maps, luma_u8, to_grid
from dedup.video import luma, to_work_u8, work_size

DEV = "cuda"
FAILED = []


def check(name, err, tol, extra=""):
    ok = err <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: max error {err:.6g} (limit {tol:g}) {extra}", flush=True)
    if not ok:
        FAILED.append(name)


# ---- decoded planes ----
def av_frame(h, w, pix_fmt, y, u, v, colorspace, color_range, chroma_loc=0):
    f = av.VideoFrame(w, h, pix_fmt)
    dt = np.uint16 if "10" in pix_fmt else np.uint8
    for p, a in zip(f.planes, (y, u, v)):
        b = np.zeros((p.height, p.line_size // dt().itemsize), dt)
        b[:, :a.shape[1]] = a
        p.update(b.tobytes())
    f.colorspace, f.color_range, f.chroma_location = colorspace, color_range, chroma_loc
    return f


def frame_planes(f):
    ten = "10" in f.format.name
    out = []
    for k, p in enumerate(f.planes[:3]):
        w = f.width if k == 0 else (f.width + 1) // 2
        a = np.frombuffer(p, np.uint16 if ten else np.uint8).reshape(p.height, -1)[:, :w]
        out.append(a[:f.height if k == 0 else (f.height + 1) // 2])
    return out


def pack(frames, lay):
    """[(y,u,v), ...] -> one uint8 buffer in the given layout (interleaved formats included)."""
    buf = np.random.default_rng(1).integers(0, 256, len(frames) * lay.frame, dtype=np.uint8)      # garbage in the padding
    bps = 2 if lay.fmt in (1, 3) else 1
    def put(off, a, pitch):
        a = np.ascontiguousarray(a)
        b = a.view(np.uint8).reshape(a.shape[0], -1)
        np.lib.stride_tricks.as_strided(buf[off:], (b.shape[0], b.shape[1]), (pitch, 1))[:] = b
    for t, (y, u, v) in enumerate(frames):
        o = t * lay.frame
        if lay.fmt == 3:
            y, u, v = y << 6, u << 6, v << 6
        put(o, y, lay.pitch_y)
        if lay.fmt >= 2:
            put(o + lay.off_u, np.stack([u, v], -1).reshape(u.shape[0], -1), lay.pitch_c)
        else:
            put(o + lay.off_u, u, lay.pitch_c); put(o + lay.off_v, v, lay.pitch_c)
    return torch.from_numpy(buf)


def reference_frames(frames):
    return np.stack([to_work_u8(f.to_ndarray(format="rgb24")) for f in frames])


def run_planes(planes, lay, T, slot0=2, cap=None, colorspace=1, full=False, loc=0, p8=False):
    H, W = work_size(lay.h, lay.w)
    cap = cap or T + 3
    out = torch.full((cap, H, W, 4), 77, dtype=torch.uint8, device=DEV)
    q = torch.zeros(max(T - 1, 1), -(-H // 8), -(-W // 8), device=DEV) if p8 else None
    dp.planes_to_pool(planes.to(DEV), lay, T, out, slot0, colorspace, full, loc, q)
    x = out[(slot0 + torch.arange(T, device=DEV)) % cap].cpu().numpy()
    assert (x[..., 3] == 0).all()
    untouched = [s for s in range(cap) if s not in {(slot0 + t) % cap for t in range(T)}]
    assert (out[untouched].cpu() == 77).all(), "wrote outside its slots"
    return (x[..., :3], q) if p8 else x[..., :3]


def test_planes():
    rng = np.random.default_rng(0)
    cases = [(1080, 1920, 1, 1), (1080, 1920, 2, 0), (720, 1280, 1, 1), (720, 1280, 6, 1), (480, 854, 1, 1), (360, 640, 1, 2), (1440, 2560, 1, 1), (1080, 2592, 9, 1), (816, 1920, 1, 1), (270, 486, 2, 1)]
    for fmt in ("yuv420p", "yuv420p10le"):
        ten = "10" in fmt
        for i, (h, w, cs, cr) in enumerate(cases):
            loc = i % 7                                                         # chroma location
            T, dt, m = 2, np.uint16 if ten else np.uint8, 1024 if ten else 256
            fr = []
            for t in range(T):
                lo = 0 if t == 0 else m // 4                                    # full-range noise (clipping everywhere), then a smooth picture
                y = rng.integers(lo, m - lo, (h, w), dtype=dt); u, v = rng.integers(lo, m - lo, (2, (h + 1) // 2, (w + 1) // 2), dtype=dt)
                if t:
                    y = np.sort(y, 1); u = np.sort(u, 0); v = np.sort(v, 1)
                fr.append((y, u, v))
            ref = reference_frames([av_frame(h, w, fmt, *p, cs, cr, loc) for p in fr]).astype(int)
            res = {}
            for f2, al in ((fmt, 1), (fmt, 32), ("p010le" if ten else "nv12", 64)):
                lay = dp.Layout.make(h, w, f2, al)
                res[f2, al] = run_planes(pack(fr, lay), lay, T, colorspace=cs, full=cr == 2, loc=loc).astype(int)
            e = np.abs(res[fmt, 1] - ref)
            same = all((r == res[fmt, 1]).all() for r in res.values())
            check(f"planes {fmt} {w}x{h} matrix {cs} range {cr} loc {loc}", int(e.max()), 2 if ten else 0, f"mean {e.mean():.5f}" + ("" if same else " LAYOUTS DIFFER"))
            if not same:
                FAILED.append("layout")


# ---- labels ----
def reference_labels(frames, master):
    """frames uint8 [T,H,W,3], master float [T-1,mh,mw] -> maps [T-1,gh,gw] as in data.PairFrames."""
    H, W = frames.shape[1:3]
    gh, gw = -(-H // 16), -(-W // 16)
    ea, out, prev = EncodeAware(), [], None
    for t, f in enumerate(frames):
        y = luma_u8(torch.from_numpy(f).to(DEV).permute(2, 0, 1))
        if t:
            out.append(ea.step(to_grid(torch.from_numpy(master[t - 1].astype(np.float32)).to(DEV), gh, gw), encode_rms(prev, y, gh, gw)))
        prev = y
    return torch.stack(out).cpu()


def kernel_labels(frames, master, lcap=None, l0=5, K=25, from_pool=True):
    T, H, W = frames.shape[:3]
    P, mh, mw = master.shape
    gh, gw = -(-H // 16), -(-W // 16)
    lcap = lcap or P + 7
    pool = torch.zeros(T, H, W, 4, dtype=torch.uint8, device=DEV)
    pool[..., :3] = torch.from_numpy(frames).to(DEV)
    p8 = torch.zeros(P, -(-H // 8), -(-W // 8), device=DEV)
    st = torch.cuda.current_stream().cuda_stream
    dp.lib().dd_pool_p8(pool.data_ptr(), T, 0, T, H, W, p8.data_ptr(), st)
    L = torch.full((lcap, gh, gw), -7.0, dtype=torch.float16, device=DEV)
    mx = torch.zeros(P, K, device=DEV)
    scratch = torch.zeros(P, gh, gw, dtype=torch.float16, device=DEV)
    m = torch.from_numpy(master).to(DEV)
    dp.lib().dd_encode_labels(p8.data_ptr(), m.data_ptr(), mh, mw, L.data_ptr(), lcap, l0, mx.data_ptr(), K, P, H, W, scratch.data_ptr(), st)
    return L[(l0 + torch.arange(P, device=DEV)) % lcap].float().cpu(), mx.cpu(), p8.cpu(), (L, lcap, l0)


def far_reference(E, p, k):
    """Label of the pair (frame p-k, frame p+1): PairFrames adds the strict steps; large values of the last step stay."""
    s = E[p - k:p].sum(0) if k else torch.zeros_like(E[p])
    return torch.where(E[p] > 2.5, E[p], torch.minimum(E[p] + s, E[p].clamp_min(2.4)))


def synthetic_run(H, W, T, rng, mh=None, mw=None):
    """Frames with held, partial and late changes, and master maps that say something else now and then."""
    gh, gw = mh or -(-H // 16), mw or -(-W // 16)
    pic = F.interpolate(torch.from_numpy(rng.integers(0, 256, (1, 3, H // 12 + 2, W // 12 + 2))).float().to(DEV), scale_factor=12)[0, :, :H, :W].clone()
    gen = torch.Generator(DEV).manual_seed(int(rng.integers(1 << 30)))
    fr, ms, pend = [], [], None
    for t in range(T):
        m = np.abs(rng.normal(0, 0.05, (gh, gw))).astype(np.float32)
        if t and t % 4 == 0:
            y, x = rng.integers(0, H - 40), rng.integers(0, W - 60)
            amp = float(rng.choice([4, 7, 40]))
            m[int(y * gh / H):int((y + 40) * gh / H) + 1, int(x * gw / W):int((x + 60) * gw / W) + 1] = amp
            pend = (t + int(rng.integers(1, 4)), y, x, amp) if rng.random() < 0.5 else None
            if not pend:
                pic[:, y:y + 40, x:x + 60] += amp * torch.from_numpy(rng.choice([-1, 1], (1, 40, 60))).to(DEV)
        elif pend and pend[0] == t:
            _, y, x, amp = pend
            pic[:, y:y + 40, x:x + 60] += amp
        fr.append((pic + 0.6 * torch.randn(pic.shape, device=DEV, generator=gen)).round_().clamp_(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy())
        if t:
            ms.append(m)
    return np.stack(fr), np.stack(ms).astype(np.float16)


def test_labels():
    rng = np.random.default_rng(3)
    for H, W, g in ((540, 960, None), (480, 854, (34, 60)), (360, 640, (34, 60)), (540, 1296, None), (270, 486, (17, 40)), (1080 // 2, 962, (20, 61))):
        T = 14
        fr, ms = synthetic_run(H, W, T, rng, *(g or ()))
        for tag, f, m in (("", fr, ms), (" zero", np.zeros_like(fr[:3]), np.zeros_like(ms[:2]))):
            ref = reference_labels(f, m)
            got, mx, p8, state = kernel_labels(f, m)
            raw = torch.stack([to_grid(torch.from_numpy(x.astype(np.float32)), *ref.shape[1:]) for x in m])
            check(f"labels {W}x{H} master {m.shape[1:]}{tag}", float((ref - got).abs().max()), 0, f"{int((ref != raw).sum())} cells refined, {int(((ref != raw) & (raw <= 2.5)).sum())} late")
            y = torch.stack([luma_u8(torch.from_numpy(x).permute(2, 0, 1)) for x in f])
            pr = F.avg_pool2d((y[1:] - y[:-1])[:, None] ** 2, 8, 8, ceil_mode=True, count_include_pad=False)[:, 0]
            check("  p8", float((pr - p8).abs().max() / pr.abs().max().clamp_min(1)), 1e-5)
            want = torch.full_like(mx, -1)
            for p in range(len(ref)):
                for k in range(min(p + 1, mx.shape[1])):
                    want[p, k] = far_reference(ref, p, k).max()
            check("  maxima", float((want - mx).abs().max()), 1e-5)
            L, lcap, l0 = state
            lst = [(lcap - 1, (l0 + p) % lcap, k + 1, 0) for p, k in ((len(ref) - 1, len(ref) - 1),)]
            dl = torch.tensor(lst, dtype=torch.int32, device=DEV)
            dp.lib().dd_far_labels(L.data_ptr(), lcap, dl.data_ptr(), 1, *ref.shape[1:], torch.cuda.current_stream().cuda_stream)
            check("  far map", float((L[lcap - 1].float().cpu() - far_reference(ref, len(ref) - 1, len(ref) - 1)).abs().max()), 1.2e-3)
    # a pair without label cuts the history: the rest must equal a run that starts after it
    fr, ms = synthetic_run(360, 640, 12, rng)
    ms2 = ms.copy(); ms2[5] = -1
    got, mx, _, _ = kernel_labels(fr, ms2)
    check("labels with a gap", float(torch.stack([(got[:5] - reference_labels(fr[:6], ms[:5])).abs().max(), (got[6:] - reference_labels(fr[6:], ms[6:])).abs().max(), (got[5] + 1).abs().max()]).max()), 0)


# ---- consensus ----
def reference_consensus(frames):
    """frames float [E,T,3,H,W] -> consensus.pair_stats of every pair as label.py stores them."""
    y = luma(frames.flatten(0, 1)).view(*frames.shape[:2], 1, *frames.shape[-2:])
    c = torch.cat([frames[:, :, 2:3] - y, frames[:, :, 0:1] - y], 2) * 0.5
    st = [pair_stats(y[:, t] - y[:, t - 1], c[:, t] - c[:, t - 1]) for t in range(1, y.shape[1])]
    return {k: torch.stack([s[k] for s in st]).cpu().numpy() for k in ("c8", "lf", "cc16")}


def test_consensus():
    rng = np.random.default_rng(5)
    for H, W, E, T in ((540, 960, 4, 5), (540, 720, 2, 3), (540, 1000, 7, 3), (540, 1296, 13, 2), (540, 710, 3, 2)):
        fr = np.stack([synthetic_run(H, W, T, np.random.default_rng(9))[0] for _ in range(1)] * E).astype(np.int16)
        fr = np.clip(fr + rng.integers(-3, 4, fr.shape), 0, 255).astype(np.uint8)
        pool = torch.zeros(E * T + 2, H, W, 4, dtype=torch.uint8, device=DEV)
        order = rng.permutation(E)
        for e in range(E):
            pool[1 + order[e] * T:1 + (order[e] + 1) * T, ..., :3] = torch.from_numpy(fr[e]).to(DEV)
        z = reference_consensus(torch.from_numpy(fr).to(DEV).permute(0, 1, 4, 2, 3).float())
        cells, strength, c8, lf, cc = dp.consensus(pool, 1 + order * T, T - 1, raw=True)
        ref = cell_maps(z)
        for n, a, b in (("c8", z["c8"], c8), ("lf", z["lf"], lf), ("cc16", z["cc16"], cc)):
            check(f"consensus {W}x{H} E={E} {n}", float(np.abs(a - b.cpu().numpy()).max() / max(np.abs(a).max(), 1)), 2e-5)
        # a strength is the root of a small power: compare powers, where the rounding error is uniform
        check("  cells^2", float(np.abs(ref.astype(np.float64) ** 2 - cells.cpu().numpy().astype(np.float64) ** 2).max() / max(ref.max() ** 2, 1)), 2e-3)
        s = final_maps(ref, np.arange(T - 1)).astype(np.float64)
        check("  strength^2", float(np.abs(s ** 2 - strength.cpu().numpy().astype(np.float64) ** 2).max() / max(s.max() ** 2, 1)), 2e-3)


# ---- real files ----
def decode(path, n0, n1, off=0):
    c = av.open(str(path)); s = c.streams.video[0]; s.thread_type = "AUTO"
    fps, tb, out = float(s.average_rate or s.guessed_rate), float(s.time_base), {}
    for f in c.decode(s):
        n = int(round(f.pts * tb * fps)) + off
        if n >= n1:
            break
        if n >= n0:
            out[n] = f
    c.close()
    return out


def to_pool(fr):
    """frames of one encode -> kernel output [T,H,W,4] on the GPU"""
    f = fr[0]
    lay = dp.Layout.make(f.height, f.width, f.format.name)
    H, W = work_size(f.height, f.width)
    out = torch.zeros(len(fr), H, W, 4, dtype=torch.uint8, device=DEV)
    dp.planes_to_pool(pack([frame_planes(x) for x in fr], lay).to(DEV), lay, len(fr), out, 0, int(f.colorspace), int(f.color_range) == 2, int(f.chroma_location))
    return out


def test_real_files():
    root = Path(__file__).resolve().parents[1] / "data/seg"
    files = sorted(root.glob("*/s0/*.mkv"))
    random.Random(4).shuffle(files)
    pick = {}
    for f in files[:400]:
        c = av.open(str(f)); s = c.streams.video[0].codec_context
        k = (s.pix_fmt, s.height, s.width, s.colorspace, s.name); c.close()
        pick.setdefault(k, f)
        if len(pick) >= 14:
            break
    for k, f in pick.items():
        c = av.open(str(f)); it = c.decode(video=0)
        fr = [next(it) for _ in range(40)][30::4]
        ref = reference_frames(fr).astype(int)
        got = to_pool(fr)[..., :3].cpu().numpy().astype(int)
        e = np.abs(ref - got)
        check(f"file {k} {f.parent.parent.name}/{f.stem}", int(e.max()), 2, f"mean {e.mean():.5f}")
        c.close()


def test_real_consensus(n_seg=3, T=40):
    root = Path(__file__).resolve().parents[1] / "data/seg"
    segs = [p.parent for p in sorted(root.glob("*/s*/strength_v3.npy"))]
    random.Random(1).shuffle(segs)
    for seg in segs[:n_seg]:
        z = np.load(seg / "consensus.npz")
        idx, names = z["idx"], [str(e) for e in z["encodes"]]
        want = np.load(seg / "strength_v3.npy", mmap_mode="r")
        k0 = len(idx) // 3
        n0 = int(idx[k0]) - 1
        while not (np.diff(idx[k0:k0 + T]) == 1).all():
            T -= 1
        fr = [decode(seg / f"{e}.mkv", n0, n0 + T + 1) for e in names]
        assert all(sorted(f) == list(range(n0, n0 + T + 1)) for f in fr), "frames missing"
        pool = torch.cat([to_pool([f[n] for n in sorted(f)]) for f in fr])
        _, s, c8, lf, cc = dp.consensus(pool, [e * (T + 1) for e in range(len(names))], T, raw=True)
        s = s.cpu().numpy().astype(np.float64); w = np.asarray(want[k0:k0 + T], np.float64)
        lab = lambda m: np.where(m > 2.5, 1, np.where(m < 0.35, 0, -1))
        check(f"stored strength_v3 {seg.parent.name}/{seg.name} E={len(names)} pairs={T}", float(np.abs(s - w).max()), 0.02 * max(1, w.max()),
              f"mean {np.abs(s - w).mean():.2e}, cell labels equal {(lab(s) == lab(w)).mean():.6f}, frame labels equal {(lab(s.max((1, 2))) == lab(w.max((1, 2)))).mean():.4f}")
        check("  c8", float(np.abs(c8.cpu().numpy() - z["c8"][k0:k0 + T]).max() / max(1, np.abs(z["c8"][k0:k0 + T]).max())), 1e-3)


# ---- pool ----
def test_pool():
    """Runs of several sizes through a small pool: every sampled pair must be the two frames and the map the reference says, while the ring overwrites itself."""
    rng = np.random.default_rng(11)
    P = dp.FramePool(budget_gb=1.6, shares={(540, 960): 0.55, (360, 640): 0.2}, other=0.2, max_run=20, max_batch=64, guard=60, p_far=0.6, p_far_undecided=0.5, seed=1)
    truth = {}                                                          # (size, g) -> (frame, run id, index in run, maps of the run)
    sizes = [(1080, 1920)] * 3 + [(720, 1280)] * 3 + [(360, 640)] * 4 + [(480, 854)]
    counts, kinds, far_seen, nb, bad, worst = {}, np.zeros(4, int), 0, 0, 0, 0.0
    warm = 2
    src, tops, lm = {}, {}, {}                                          # tops: per-pair maxima of the reference maps
    for s in set(sizes):                                                # sources at working size, upsampled planes would not be exact: feed planes directly
        for v in range(3):
            h, w = s
            fr, ms = synthetic_run(h, w, 16, rng, 34, 60)
            pl = [(f[..., 0], f[::2, ::2, 1], f[::2, ::2, 2]) for f in fr]          # any planes do
            ref = reference_frames([av_frame(h, w, "yuv420p", *p, 1, 1) for p in pl])
            lay = dp.Layout.make(h, w)
            ms[:, ...] = np.where(np.arange(1, 16)[:, None, None] == 4 * (v + 1), ms, np.minimum(ms, 0.1))
            src[s, v] = (pack(pl, lay).pin_memory(), lay, ms, torch.from_numpy(ref).to(DEV), reference_labels(ref, ms).to(DEV))
            tops[s, v] = src[s, v][4].amax((1, 2)).tolist()
    t0 = time.time()
    for it in range(330):
        if time.time() - t0 > 40:
            break
        s = sizes[rng.integers(len(sizes))]
        v = int(rng.integers(3)); planes, lay, ms, ref, lab = src[s, v]
        W = work_size(*s)
        g0 = counts.get(W, 0); counts[W] = g0 + 16
        P.add_run(planes, ms, lay, 1, warm=warm)
        for t in range(16):
            truth[W, g0 + t] = (ref, t, lab); lm[W, g0 + t] = tops[s, v]
        if it % 3 == 2:
            torch.cuda.synchronize()
            b = P.sample(48)
            if b is None:
                continue
            for _ in range(2):                                          # two more runs land between sample() and the reader
                if it % 2: P.add_run(planes, ms, lay, 1, warm=warm); g0 = counts[W]; counts[W] += 16; truth.update({(W, g0 + t): (ref, t, lab) for t in range(16)}); lm.update({(W, g0 + t): tops[s, v] for t in range(16)})
            A, B, E = dp.materialize(b)
            nb += 1
            r, errs = P.rings[b.size], []
            assert (b.desc.cpu().numpy() == b.host).all()
            for i, (sa, sb, sl, fl, gap, kind, _, _) in enumerate(b.host.tolist()):
                ga, gb = [max(g for g in range(s_, counts[b.size], r.cap) if g < counts[b.size] - (2 * 16 if it % 2 and b.size == W else 0)) for s_ in (sa, sb)]
                fa, ta, la = truth[b.size, ga]; fb, tb, lb = truth[b.size, gb]
                assert fa is fb and tb - ta == gap and ta >= warm, (ta, tb, gap)
                a, c, e = fa[ta].permute(2, 0, 1).float(), fb[tb].permute(2, 0, 1).float(), far_reference(la, tb - 1, gap - 1)
                assert gap == 1 or max(lm[b.size, ga][ta:tb - 1]) < 0.2
                if fl & 1: a, c, e = a.flip(-1), c.flip(-1), e.flip(-1)
                if fl & 2: a, c, e = a.flip(-2), c.flip(-2), e.flip(-2)
                if fl & 4: a, c = c, a
                errs.append(torch.stack([(A[i] - a).abs().max(), (B[i] - c).abs().max(), (E[i] - e).abs().max()]))
                m = lm[b.size, gb][tb - 1]
                bad += kind != (0 if m < 0.35 else 1 if m <= 2.5 else 2 if m < 8 else 3)
                bad += bool(fl & 2) and b.size[0] % 16 != 0
                kinds[kind] += 1; far_seen += gap > 1
            worst = max(worst, float(torch.stack(errs).max()))
    print("     ", {k: v for k, v in P.stats().items()})
    check(f"pool: {nb} batches, kinds {kinds.tolist()}, far {far_seen}", worst, 1.2e-3)
    check("pool: wrong kind or flag", bad, 0)
    if nb < 50 or far_seen < 100 or kinds.min() == 0 or min(r.total / r.cap for r in P.rings.values()) < 1.2:
        FAILED.append("pool test did not cover enough"); print("FAIL coverage", nb, far_seen, kinds)


def test_draw(rounds=400):
    """Sampling alone, on the CPU: the wanted mix, no pair twice in a batch unless the stock is smaller than the batch, worn pairs rest."""
    from types import SimpleNamespace as NS
    rng = np.random.default_rng(5); N = 48; mix = np.array((0.5, 0.04, 0.28, 0.18))
    for name, stock in (("plenty", (400, 80, 200, 900)), ("few weak changes", (300, 50, 5, 900)), ("no weak changes", (300, 50, 0, 900)), ("only strong", (0, 0, 0, 60)), ("less than a batch", (9, 3, 2, 11))):
        kind = np.repeat(np.arange(4), stock); rng.shuffle(kind); r = NS(kind=kind, uses=np.zeros(len(kind), np.float32)); ok = rng.random(len(kind)) < 0.9
        P = NS(rng=rng, mix=mix, max_uses=8); rep = wrong = 0; share = np.zeros(4); top = 0
        for _ in range(rounds):
            enough = np.count_nonzero(ok & (r.uses < 8)) >= N; b = dp.FramePool._draw(P, r, ok, N)
            rep += np.count_nonzero(ok) >= N and len(np.unique(b)) < N; wrong += len(b) != N or not ok[b].all(); share += np.bincount(kind[b], minlength=4) / N / rounds
            if enough: top = max(top, r.uses.max())
            r.uses[rng.random(len(kind)) < 0.05] = 0             # new pairs replace old ones
        check(f"draw, {name}: batches with a repeated pair", rep, 0); check(f"draw, {name}: wrong slots", wrong, 0); check(f"draw, {name}: most uses of a pair while fresh ones suffice", max(top - 8, 0), 0, f"shares {share.round(3).tolist()}")
        if name == "plenty": check("draw, plenty: distance from the wanted mix", float(np.abs(share - mix).max()), 0.02)


def test_other_sizes():
    """Sizes without a share: ignored when shares are given, otherwise a few small rings that replace each other."""
    P = dp.FramePool(budget_gb=0.6, shares={(360, 640): 1.0}, max_run=8, max_batch=8, guard=16)
    Q = dp.FramePool(budget_gb=0.6, shares={(360, 640): 0.5}, other=0.25, max_run=8, max_batch=8, guard=16)
    for k, (h, w) in enumerate([(360, 640), (270, 480), (360, 480), (272, 480), (360, 640), (270, 480)] * 2):
        lay = dp.Layout.make(h, w)
        x = torch.randint(0, 255, (8 * lay.frame,), dtype=torch.uint8).pin_memory()
        for pool in (P, Q):
            pool.add_run(x, np.zeros((7, -(-h // 16), -(-w // 16)), np.float16), lay, warm=0).synchronize()
    ok = list(P.rings) == [(360, 640)] and P.dropped == 8 and len(Q.rings) == 3 and Q.dropped == 0 and P.available() == 28 and P.sample(8).size == (360, 640)
    for _ in range(20):
        b = Q.sample(4)
        ok &= b is not None and b.size in Q.rings and b.frames.shape[1:3] == b.size
    check("pool: sizes without a share", int(not ok), 0, f"{list(Q.rings)} {P.dropped} {P.available()}")


def test_overwrite(rounds=5):
    """The training stream lags far behind while the ring is overwritten completely: the batch must still see its own frames."""
    H, W, T = 360, 640, 16
    P = dp.FramePool(budget_gb=0.35, shares={(H, W): 1.0}, max_run=T, max_batch=32, guard=64, p_far=0.5, p_swap=0, p_flip=0, seed=3)
    lay = dp.Layout.make(H, W)
    R = 61                                                              # prepared runs, used in turn; every frame is a flat grey
    value = lambda g: 16 + (g // T % R * T + g % T) % 211
    gray = torch.from_numpy(reference_frames([av_frame(H, W, "yuv420p", np.full((H, W), y, np.uint8), np.full((H // 2, W // 2), 128, np.uint8), np.full((H // 2, W // 2), 128, np.uint8), 1, 1) for y in range(256)])[:, 0, 0, 0]).to(DEV)
    ms = np.zeros((T - 1, 23, 40), np.float16)
    dev = torch.full((R, T, lay.frame), 128, dtype=torch.uint8, device=DEV)
    dev[..., :H * W] = torch.from_numpy(value(np.arange(R * T))).to(DEV, torch.uint8).view(R, T, 1)
    n, late, big, bad = 0, 0, torch.randn(5000, 5000, device=DEV), []
    def add():
        nonlocal n
        P.add_run(dev[n % R].view(-1), ms, lay, warm=0)
        n += 1
    for _ in range(30):
        add()
    cap = P.rings[H, W].cap
    for r in range(rounds):
        torch.cuda.synchronize()
        total = P.rings[H, W].total
        b = P.sample(32)
        g = np.stack([total - cap + (b.host[:, k] - total) % cap for k in (0, 1)])       # absolute frame numbers behind the slots
        want = gray[torch.from_numpy(value(g)).to(DEV)].float()
        for _ in range(40):
            big = (big @ big).clamp_(-1, 1)                             # some 0.5 s of work in front of the reader
        A, B, _ = dp.materialize(b)
        bad.append(torch.stack([(A - want[0].view(-1, 1, 1, 1)).abs().amax(), (B - want[1].view(-1, 1, 1, 1)).abs().amax()]))
        ev = torch.cuda.current_stream().record_event()
        for _ in range(cap // T + 2):                                   # overwrite every slot while the reader is still waiting
            add()
        late += not ev.query()
    # `late`: rounds in which the reader still had work queued when the last run was added, otherwise the test shows nothing
    check(f"overwrite: {rounds} batches behind a slow stream, ring of {cap} frames, {n * T} frames added, {late} rounds late", float(torch.stack(bad).max()), 0)
    if late < 2:
        FAILED.append("overwrite test: the reader was never late")


# ---- speed ----
def bench():
    from dedup.gpu_gate import Slice
    sl = Slice()
    def timed(name, unit, per_call, f, n):
        f(); torch.cuda.synchronize()
        best = 1e9
        for _ in range(3):
            t = time.perf_counter()
            for _ in range(n):
                f()
            torch.cuda.synchronize()
            best = min(best, (time.perf_counter() - t) / n)
        print(f"{name}: {best * 1e6:.0f} us per call, {per_call / best:,.0f} {unit}/s", flush=True)
    st = torch.cuda.current_stream().cuda_stream
    T = 24
    sl.acquire()
    try:
        for fmt, h, w in (("yuv420p", 1080, 1920), ("yuv420p", 720, 1280), ("yuv420p", 480, 854), ("yuv420p", 360, 640), ("yuv420p10le", 1080, 1920), ("nv12", 1080, 1920)):
            lay = dp.Layout.make(h, w, fmt)
            planes = torch.randint(0, 200, (T * lay.frame,), dtype=torch.uint8, device=DEV)
            H, W = work_size(h, w)
            pool = torch.zeros(T, H, W, 4, dtype=torch.uint8, device=DEV)
            p8 = torch.zeros(T - 1, -(-H // 8), -(-W // 8), device=DEV)
            timed(f"planes_to_pool + p8 {fmt} {w}x{h}", "frames", T, lambda: dp.planes_to_pool(planes, lay, T, pool, 0, 1, False, 1, p8), 40)
        H, W, gh, gw = 540, 960, 34, 60
        pool = torch.randint(0, 200, (T, H, W, 4), dtype=torch.uint8, device=DEV); p8 = torch.zeros(T - 1, 68, 120, device=DEV)
        timed("pool_p8 540p", "pairs", T - 1, lambda: dp.lib().dd_pool_p8(pool.data_ptr(), T, 0, T, H, W, p8.data_ptr(), st), 40)
        m = torch.rand(T - 1, gh, gw, dtype=torch.float16, device=DEV) * 4
        L = torch.zeros(64, gh, gw, dtype=torch.float16, device=DEV); mx = torch.zeros(T, 25, device=DEV); sc = torch.zeros(T, gh, gw, dtype=torch.float16, device=DEV)
        timed("encode_labels 540p (refine + maxima of all depths)", "pairs", T - 1, lambda: dp.lib().dd_encode_labels(p8.data_ptr(), m.data_ptr(), gh, gw, L.data_ptr(), 64, 0, mx.data_ptr(), 25, T - 1, H, W, sc.data_ptr(), st), 40)
        E, P = 12, 24
        fr = torch.randint(0, 200, (E * (P + 1), H, W, 4), dtype=torch.uint8, device=DEV)
        timed(f"consensus E={E}", "pairs", P, lambda: dp.consensus(fr, [e * (P + 1) for e in range(E)], P), 10)
        del fr, pool
        P = dp.FramePool(budget_gb=4)
        lay = dp.Layout.make(1080, 1920)
        pin = [torch.randint(0, 200, (T * lay.frame,), dtype=torch.uint8).pin_memory() for _ in range(2)]
        ms = np.random.default_rng(0).random((T - 1, gh, gw), np.float32).astype(np.float16) * np.random.default_rng(1).choice([0.15, 1.0, 5.0, 20.0], (T - 1, 1, 1), p=[.6, .1, .15, .15]).astype(np.float16)
        add, smp, fl = [], [], []
        def go(n):
            for i in range(n):
                a = time.perf_counter()
                fl.append(P.add_run(pin[i & 1], ms, lay))
                add.append(time.perf_counter() - a)
                if i % 3 == 2:
                    a = time.perf_counter()
                    if P.sample(64) is not None:
                        smp.append(time.perf_counter() - a)
                if len(fl) > 4:                                          # the loader never has more runs in flight than this
                    fl.pop(0).synchronize()
        go(40); torch.cuda.synchronize(); add.clear(); smp.clear()
        n, t = 200, time.perf_counter()
        go(n); torch.cuda.synchronize()
        t = time.perf_counter() - t
        us = lambda v: f"{np.median(v) * 1e6:.0f} us (p90 {np.quantile(v, 0.9) * 1e6:.0f})"
        print(f"FramePool from pinned memory, 1080p runs of {T}: {n * T / t:,.0f} frames/s, {n * T * lay.frame / t / 1e9:.1f} GB/s upload; host time add_run {us(add)}, sample(64) {us(smp)}", flush=True)
    finally:
        sl.release()


if __name__ == "__main__":
    torch.set_num_threads(4)
    if "--bench" in sys.argv:
        bench()
    else:
        test_planes(); test_labels(); test_consensus(); test_draw(); test_pool(); test_other_sizes(); test_overwrite()
        if "--real" in sys.argv:
            test_real_files(); test_real_consensus()
        print("FAILED: " + ", ".join(FAILED) if FAILED else "all passed")
        sys.exit(bool(FAILED))
