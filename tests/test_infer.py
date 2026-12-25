"""FastDedup (one CUDA kernel) against dedup.model_v3 in fp32 and against the preprocessing of dedup.infer.

    python tests/test_infer.py                 parity tests (under 20 s of GPU time)
    python tests/test_infer.py --speed         latency next to AnimeDedup v2, under the shared GPU lock
    python tests/test_infer.py --weights X.pt  adds real frame pairs with trained weights
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dedup.fast import FastDedup, load_model  # noqa: E402
from dedup.model_v3 import DedupNetV3  # noqa: E402
from dedup.video import to_work  # noqa: E402

VAL = ROOT / "data" / "cache" / "val2"


def random_model(seed, scale=5.0, **kw):
    """Random weights with gains near 1 and an output of the size a trained network has (logits around +-5)."""
    torch.manual_seed(seed)
    m = DedupNetV3(**kw).eval()
    with torch.no_grad():
        for p in (x for n, x in m.named_parameters() if n.endswith("gain")):
            p.mul_(torch.empty_like(p).uniform_(0.8, 1.2))
        for n, p in m.named_parameters():
            if n.endswith("bias"):
                p.normal_(0, 0.1)
        if m.ctx is not None:
            m.ctx.weight.normal_(0, 0.03)
        m.fc2.weight.mul_(scale / m.fc2.weight.norm() / 2)
    return m


def reference(m, a, b):
    """(logit, cell map) in fp32 from uint8 frames of working size."""
    with torch.inference_mode():
        lo, cell = m(a.float() / 255, b.float() / 255)
    return lo.item(), cell[0, 0]


def frames(h, w, seed, noise=9):
    g = torch.Generator("cuda").manual_seed(seed)
    a = torch.randint(0, 256, (1, 3, h, w), dtype=torch.uint8, device="cuda", generator=g)
    a = torch.nn.functional.avg_pool2d(a.float(), 5, 1, 2).round().byte()                 # some spatial correlation
    d = torch.randint(-noise, noise + 1, a.shape, device="cuda", generator=g)
    d[..., : h // 2, :] = 0
    return a, (a.int() + d).clamp(0, 255).byte()


def test_network(verbose=True):
    worst = 0.0
    configs = [dict(), dict(width=(16, 48, 80, 96), blocks=(1, 1, 1), head=48), dict(width=(32, 32, 64, 64), blocks=(0, 1, 3), head=32, ctx=False),
               dict(width=(16, 16, 112, 128), blocks=(2, 0, 1), head=128)]
    for i, kw in enumerate(configs):
        m = random_model(i, **kw)
        f = FastDedup(m)
        ref = m.cuda()
        for h, w in ((540, 960), (480, 854), (360, 640), (540, 1296), (540, 720), (33, 47), (270, 2)):
            if h == 270:
                w = 480
            for kind in ("random", "zero", "same", "extreme"):
                a, b = frames(h, w, i)
                if kind == "zero":
                    a = torch.zeros_like(a); b = a
                elif kind == "same":
                    b = a
                elif kind == "extreme":
                    a = torch.zeros_like(a); b = torch.full_like(a, 255)
                want, cell = reference(ref, a, b)
                got = f.logit(a, b)
                got_cell = f.buffer(4, f._plan_for(h, w))[..., 0].cuda()
                tol = 1e-2 * max(1.0, abs(want) / 5)
                ce = (got_cell - cell).abs().max().item() / max(1.0, cell.abs().max().item())
                assert abs(got - want) < tol and ce < 1e-2, (kw, h, w, kind, got, want, ce)
                worst = max(worst, abs(got - want) / max(1.0, abs(want) / 5))
        f.close()
    if verbose:
        print(f"network: {len(configs)} configurations x 7 sizes x 4 inputs, largest logit error {worst:.2e} at a logit scale of 5")


def test_sensitivity(verbose=True):
    """The comparison must notice a single wrong weight."""
    m = random_model(0)
    a, b = frames(540, 960, 0)
    good = FastDedup(m)
    x = good.logit(a, b)
    good.close()
    want, _ = reference(m.cuda(), a, b)
    bad = random_model(0)
    with torch.no_grad():
        bad.s16[1].b.bias[77] += 1.0
    f = FastDedup(bad)
    y = f.logit(a, b)
    f.close()
    assert abs(x - want) < 1e-2 < abs(y - want), (x, y, want)
    if verbose:
        print(f"sensitivity: error {abs(x - want):.1e}, with one wrong bias {abs(y - want):.1e}")


def prepared(frame):
    """The working frame as dedup.infer.AnimeDedup.prepare computes it, as 8-bit levels (H, W, 3)."""
    frame = frame[None] if frame.dim() == 3 else frame
    x = to_work(frame.float()).mul_(255.0) if frame.is_floating_point() else to_work(frame.float())
    return x.round_().clamp_(0, 255).byte()[0].permute(1, 2, 0).cpu()


def test_preprocessing(verbose=True):
    f = FastDedup(random_model(0))
    out = []
    for h, w in ((1080, 1920), (2160, 3840), (720, 1280), (1080, 1440), (800, 1920), (1440, 2560), (480, 854), (540, 960), (719, 1001)):
        u = frames(h, w, 1)[0]
        for name, x, y in (("u8", u, u), ("u8 hwc", u, u[0].permute(1, 2, 0).contiguous()), ("fp16", u.half() / 255, None), ("fp32", u.float() / 255, None),
                           ("fp32 rnd", torch.rand(1, 3, h, w, device="cuda"), None), ("u8 crop", u[..., 1:, 1:], None) if h == 1081 else ("fp16 3d", (u.half() / 255)[0], None)):
            y = x if y is None else y
            f.reset()
            assert f(y) is False
            got = f.buffer(0 if f.lib.dd_infer_ref(f.plan.p) == 0 else 1)[..., :3]
            d = (got.int() - prepared(x).int()).abs()
            exact = name != "fp32 rnd" and (h % got.shape[0] == 0)
            assert d.max().item() <= (0 if exact else 1), (h, w, name, d.max().item(), (d > 0).float().mean().item())
            out.append((d > 0).float().mean().item())
        torch.cuda.empty_cache()
    f.close()
    if verbose:
        print(f"preprocessing: integer factors exact, others within one level (at most {max(out):.2%} of the values differ)")


def sequence(n=40, h=1080, w=1920):
    """Frames with repeats of the last kept frame, small noise and real changes."""
    g = torch.Generator("cuda").manual_seed(5)
    r = np.random.default_rng(0)
    base = frames(h, w, 3)[0]
    out = []
    for i in range(n):
        k = r.integers(3)
        if k == 2:
            base = torch.roll(base, int(r.integers(1, 9)), 3)
        x = base
        if k == 1:
            x = (base.int() + torch.randint(-2, 3, base.shape, device="cuda", generator=g)).clamp(0, 255).byte()
        out.append(x)
    return out


def test_stateful(verbose=True):
    """Sequential and pipelined decisions equal a reference loop with the fp32 network."""
    m = random_model(2)
    seq = sequence()
    ref_m = random_model(2).cuda()
    work = [to_work(x.float()).round_().clamp_(0, 255).byte() for x in seq]
    lo = [reference(ref_m, work[0], x)[0] for x in work[1:]]
    shift = statistics.median(lo)                                  # so that both decisions occur
    with torch.no_grad():
        m.fc2.bias -= shift; ref_m.fc2.bias -= shift
    want, logits, ref = [], [], None
    for x in work:
        if ref is None:
            ref = x; want.append(False); logits.append(None); continue
        v = reference(ref_m, ref, x)[0]
        logits.append(v)
        want.append(v <= 0)
        if v > 0:
            ref = x
    f = FastDedup(m)
    a = [f(x) for x in seq]
    f.reset()
    b = []
    for i, x in enumerate(seq):
        f.submit(x.half() / 255 if i & 1 else x)
        if i >= 7:
            b.append(f.result())
    while f.pending:
        b.append(f.result())
    margin = min(abs(v) for v in logits if v is not None)
    assert a == want and b == want, (a, b, want, margin)
    assert 0 < sum(want) < len(want) - 1
    f.close()
    if verbose:
        print(f"stateful: {len(seq)} frames, {sum(want)} dropped, sequential and pipelined identical to the reference (smallest |logit| {margin:.3f})")


def test_real_pairs(weights=None, n=96, verbose=True):
    if not (VAL / "a_540x960.npy").exists():
        print("real pairs: no data, skipped")
        return
    m = load_model(weights) if weights else random_model(4)
    A, B = (np.load(VAL / f"{k}_540x960.npy", mmap_mode="r") for k in "ab")
    idx = np.linspace(0, len(A) - 1, n).astype(int)
    pairs = []
    for i in idx:
        a, b = (torch.from_numpy(np.array(X[i])).cuda() for X in (A, B))
        if a.shape[0] == 3:
            a, b = a.permute(1, 2, 0), b.permute(1, 2, 0)
        pairs.append((a.contiguous(), b.contiguous()))
    ref = load_model(weights).cuda() if weights else random_model(4).cuda()
    chw = lambda t: t.permute(2, 0, 1)[None]
    if weights is None:
        s = statistics.median(reference(ref, chw(a), chw(b))[0] for a, b in pairs)
        with torch.no_grad():
            m.fc2.bias -= s; ref.fc2.bias -= s
    f = FastDedup(m)
    err, flips, near, scale = 0.0, 0, [], []
    for a, b in pairs:
        want = reference(ref, chw(a), chw(b))[0]
        got = f.logit(a, b)
        assert f.is_duplicate(a, b) == (got <= 0)
        err = max(err, abs(got - want)); scale.append(abs(want))
        if (got <= 0) != (want <= 0):
            flips += 1; near.append(want)
    f.close()
    assert err < 1e-2 * max(1.0, max(scale) / 5) and flips == 0, (err, flips, near)
    if verbose:
        print(f"real pairs ({'trained' if weights else 'random'} weights): {n} pairs, largest logit error {err:.2e} (|logit| up to {max(scale):.1f}), {flips} decisions differ")


def test_open_frames():
    """Open frames submitted from two streams keep their order; other calls cannot overwrite their results."""
    f, s2 = FastDedup(random_model(0)), torch.cuda.Stream()
    x = [frames(1080, 1920, s)[0] for s in range(6)]
    seq = [x[(i // 3 * 5) % 6] for i in range(120)]
    want = [(f(t), f.last_logit) for t in seq]
    for _ in range(3):
        f.reset()
        for i, t in enumerate(seq):
            with torch.cuda.stream(s2 if i & 1 else torch.cuda.default_stream()):
                f.submit(t)
        assert [(f.result(), f.last_logit) for _ in seq] == want
    f.reset()
    for t in seq:
        f.submit(t)
    try:
        for _ in range(200):
            f.logit(x[0], x[1])
        raise AssertionError("results of open frames were overwritten")
    except RuntimeError:
        pass
    assert [(f.result(), f.last_logit) for _ in seq] == want
    f.close()


def speed(weights=None):
    from dedup.gpu_gate import Slice
    from dedup.infer import AnimeDedup
    fast = FastDedup(load_model(weights) if weights else random_model(0))
    v2 = AnimeDedup(str(ROOT / "weights" / "dedupnet_v2.pt")); v3 = AnimeDedup(weights) if weights else None
    sl = Slice()
    pc = time.perf_counter
    for h, w in ((1080, 1920), (720, 1280), (480, 854), (2160, 3840)):
        for dt in ("fp16", "u8"):
            x = [(frames(h, w, s)[0]) for s in (1, 2)]
            x = [t.half() / 255 for t in x] if dt == "fp16" else x
            sl.acquire()
            try:
                row = []
                for d in (v2, fast, v3) if v3 else (v2, fast):
                    d.reset()
                    for i in range(50):
                        d(x[i & 1])
                    runs, calls = [], []
                    for _ in range(5):
                        t0 = pc()
                        for i in range(200):
                            t = pc(); d(x[i & 1]); calls.append(pc() - t)
                        runs.append((pc() - t0) / 200 * 1e6)
                    row.append((statistics.median(runs), min(runs), min(calls) * 1e6))
                runs = []
                for _ in range(5):
                    t0 = pc()
                    for i in range(200):
                        fast.submit(x[i & 1])
                        if i >= 4:
                            fast.result()
                    while fast.pending:
                        fast.result()
                    runs.append((pc() - t0) / 200 * 1e6)
            finally:
                sl.release()
            print(f"{h}p {dt:4s}: v2 {row[0][0]:6.0f} us (min {row[0][1]:.0f}) | v3 fast {row[1][0]:5.0f} us (min {row[1][1]:.0f}, fastest call {row[1][2]:.0f})"
                  f" | {row[0][0] / row[1][0]:.1f}x | pipelined {statistics.median(runs):.0f} us (min {min(runs):.0f}) per frame"
                  + (f" | v3 in PyTorch {row[2][0]:.0f} us" if v3 else ""), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--weights")
    o = ap.parse_args()
    if o.speed:
        speed(o.weights)
    else:
        test_network(); test_sensitivity(); test_preprocessing(); test_stateful(); test_open_frames(); test_real_pairs()
        if o.weights:
            test_real_pairs(o.weights)
        print("ok")
