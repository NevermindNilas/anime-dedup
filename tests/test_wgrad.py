"""Parity and speed of cuda/wgrad.cu against PyTorch.   python tests/test_wgrad.py [--speed] [--batch 48]"""
import argparse
import ctypes
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
P, I = ctypes.c_void_p, ctypes.c_int


def load(path=ROOT / "cuda/lib/libdd_wgrad.so"):
    lib = ctypes.CDLL(str(path))
    lib.dd_wgrad_scratch.restype, lib.dd_wgrad_scratch.argtypes = ctypes.c_size_t, [I] * 6
    lib.dd_conv_wgrad.restype, lib.dd_conv_wgrad.argtypes = None, [P] * 4 + [I] * 6 + [P, P]
    lib.dd_stem_fwd.restype, lib.dd_stem_fwd.argtypes = None, [P] * 5 + [I] * 4 + [P]
    lib.dd_stem_wgrad.restype, lib.dd_stem_wgrad.argtypes = None, [P] * 5 + [I] * 4 + [P, P]
    return lib


def stream():
    return torch.cuda.current_stream().cuda_stream


def cdiv(a, b):
    return -(-a // b)


def call_wgrad(lib, x, g, stride):
    n, h, w, ci = x.shape
    co = g.shape[-1]
    nb = lib.dd_wgrad_scratch(n, h, w, ci, co, stride)
    scratch = torch.full((nb // 4 + 16,), float("nan"), device="cuda")        # stale scratch must not matter; the tail must stay untouched
    dw = torch.full((co, 3, 3, ci), 7.0, device="cuda")
    db = torch.full((co,), 7.0, device="cuda")
    lib.dd_conv_wgrad(x.data_ptr(), g.data_ptr(), dw.data_ptr(), db.data_ptr(), n, h, w, ci, co, stride, scratch.data_ptr(), stream())
    torch.cuda.synchronize()
    assert scratch[nb // 4:].isnan().all(), "wrote past the scratch size it asked for"
    return dw, db


def ref_wgrad(x, g, stride, dt=torch.float64):
    """x, g NHWC; result in the kernel layout [Cout, 3, 3, Cin]."""
    xx, gg = x.permute(0, 3, 1, 2).to(dt), g.permute(0, 3, 1, 2).to(dt)
    dw = torch.nn.grad.conv2d_weight(xx, (g.shape[-1], x.shape[-1], 3, 3), gg, stride=stride, padding=1)
    return dw.permute(0, 2, 3, 1), gg.sum((0, 2, 3))


def rel(a, b):
    b = b.double()
    return ((a.double() - b).norm() / b.norm().clamp_min(1e-30)).item()


def maxrel(a, b):
    b = b.double()
    return ((a.double() - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


def make(n, h, w, ci, co, stride, kind):
    gen = torch.Generator("cuda").manual_seed(h * 1000 + w + ci + co)
    ho, wo = cdiv(h, stride), cdiv(w, stride)
    x = torch.randn(n, h, w, ci, device="cuda", generator=gen)
    g = torch.randn(n, ho, wo, co, device="cuda", generator=gen)
    if kind == "relu":                                                       # what the network feeds: x >= 0, g of mixed sign with a mean
        x, g = x.relu(), 0.05 * g + 0.02
    elif kind == "zero":
        x = x * 0
    elif kind == "impulse":                                                  # only the last pixel and the first pixel are set
        x, g = x * 0, g * 0
        x[0, 0, 0], g[0, 0, 0] = 1, 2
        x[-1, -1, -1], g[-1, -1, -1] = 3, 1
    return x.half(), g.half()


def test_conv_wgrad(lib):
    cases = [(2, 135, 240, 32, 32, 1), (2, 270, 480, 16, 32, 2), (2, 135, 240, 32, 64, 2), (3, 68, 120, 64, 64, 1), (3, 68, 120, 64, 128, 2),
             (5, 34, 60, 128, 128, 1), (1, 34, 60, 128, 128, 1), (2, 67, 107, 48, 96, 2), (2, 34, 54, 96, 96, 1), (1, 68, 120, 48, 48, 1),
             (2, 61, 81, 32, 48, 2), (1, 23, 40, 64, 48, 1), (1, 45, 81, 16, 48, 2), (1, 33, 47, 48, 64, 1), (1, 33, 47, 48, 32, 2),
             (1, 33, 47, 32, 32, 2), (1, 40, 50, 16, 16, 1), (1, 41, 51, 32, 16, 2), (2, 3, 5, 32, 32, 1), (3, 1, 1, 64, 64, 1), (1, 2, 17, 16, 32, 2),
             (1, 34, 81, 96, 128, 1), (4, 1, 33, 128, 64, 2)]
    worst = 0.0
    for c in cases:
        for kind in ("randn", "relu", "zero", "impulse"):
            x, g = make(*c, kind)
            dw, db = call_wgrad(lib, x, g, c[-1])
            rw, rb = ref_wgrad(x, g, c[-1])
            if kind == "zero":
                assert (dw == 0).all(), (c, kind)
                ew, eb = 0.0, rel(db, rb)
            else:
                ew, eb = maxrel(dw, rw), maxrel(db, rb)
            worst = max(worst, ew, eb)
            assert ew < 2e-5 and eb < 2e-5, (c, kind, ew, eb)
    print(f"dd_conv_wgrad: {len(cases)} shapes x 4 inputs, worst error (max-norm, relative to the largest element) {worst:.2e}")


def test_conv_wgrad_batch(lib, n=48):
    """Training-size batch with positive-mean features: long sums must not drift."""
    for h, w, ci, co, s in ((135, 240, 32, 32, 1), (68, 120, 64, 128, 2), (34, 60, 128, 128, 1)):
        x, g = make(n, h, w, ci, co, s, "relu")
        dw, db = call_wgrad(lib, x, g, s)
        rw = sum(ref_wgrad(x[i:i + 8], g[i:i + 8], s)[0] for i in range(0, n, 8))
        rb = g.double().sum((0, 1, 2))
        e = (rel(dw, rw), maxrel(dw, rw), rel(db, rb))
        print(f"  batch {n} {h}x{w} {ci}->{co} s{s}: dw {e[0]:.2e} (max {e[1]:.2e})  db {e[2]:.2e}")
        assert max(e) < 1e-4, e


# ---------------------------------------------------------------------------------------------------- stem
def stem_input(pool, desc):
    """The network input exactly as the spec defines it, NCHW fp32."""
    a, b = [], []
    for sa, sb, _, fl, *_ in desc.tolist():
        if fl & 4:
            sa, sb = sb, sa
        dims = [d for d, bit in ((1, 1), (0, 2)) if fl & bit]
        for dst, s in ((a, sa), (b, sb)):
            f = pool[s, :, :, :3].float()
            dst.append(f.flip(dims) if dims else f)
    a, b = torch.stack(a).permute(0, 3, 1, 2), torch.stack(b).permute(0, 3, 1, 2)
    d = (b - a) * (8 / 255)
    return torch.cat([a / 255, d, d.abs()], 1)


def make_stem(n, h, w, co, kind="rand", seed=0):
    gen = torch.Generator("cuda").manual_seed(seed + h + w)
    cap = n + 3
    pool = torch.randint(0, 256, (cap, h, w, 4), dtype=torch.uint8, device="cuda", generator=gen)   # 4th byte is garbage on purpose
    if kind == "near":                                                       # what the network sees: B close to A
        pool = (pool[:1].int() + torch.randint(-3, 4, pool.shape, device="cuda", generator=gen)).clamp(0, 255).to(torch.uint8)
    elif kind == "zero":
        pool = pool * 0
    desc = torch.zeros(n, 8, dtype=torch.int32, device="cuda")
    for i in range(n):
        desc[i, 0], desc[i, 1], desc[i, 3] = (i * 2 + 1) % cap, (i * 3) % cap, i % 8
    wt = (torch.randn(co, 3, 3, 9, device="cuda", generator=gen) * 0.15).half()
    bias = torch.randn(co, device="cuda", generator=gen) * 0.1
    g = (torch.randn(n, cdiv(h, 2), cdiv(w, 2), co, device="cuda", generator=gen) * 0.05 + 0.02).half()
    return pool, desc, wt, bias, g


STEM = [(8, 540, 960, 16), (8, 480, 854, 16), (1, 360, 640, 16), (2, 540, 1296, 16), (9, 37, 53, 16), (8, 38, 51, 32), (3, 1, 1, 16), (8, 2, 33, 48)]


def test_stem_fwd(lib):
    worst = 0.0
    for n, h, w, co in STEM:
        for kind in ("rand", "near", "zero"):
            pool, desc, wt, bias, _ = make_stem(n, h, w, co, kind)
            y = torch.full((n * cdiv(h, 2) * cdiv(w, 2) * co + 64,), 7.0, dtype=torch.half, device="cuda")
            lib.dd_stem_fwd(pool.data_ptr(), desc.data_ptr(), y.data_ptr(), wt.data_ptr(), bias.data_ptr(), n, h, w, co, stream())
            torch.cuda.synchronize()
            assert (y[-64:] == 7).all(), "wrote past the end"
            r = F.relu(F.conv2d(stem_input(pool, desc), wt.float().permute(0, 3, 1, 2), bias, 2, 1)).permute(0, 2, 3, 1)
            e = maxrel(y[:-64].view_as(r), r)
            worst = max(worst, e)
            assert e < 1.5e-3, (n, h, w, co, kind, e)
    print(f"dd_stem_fwd: {len(STEM)} shapes x 3 inputs (all flip/swap flags), worst error {worst:.2e} (one fp16 ulp of the largest value: 4.9e-04)")


def test_stem_wgrad(lib):
    worst = 0.0
    for n, h, w, co in STEM:
        for kind in ("rand", "near", "zero"):
            pool, desc, _, _, g = make_stem(n, h, w, co, kind)
            nb = lib.dd_wgrad_scratch(n, h, w, 9, co, 2)
            scratch = torch.full((nb // 4 + 16,), float("nan"), device="cuda")
            dw, db = torch.full((co, 3, 3, 9), 7.0, device="cuda"), torch.full((co,), 7.0, device="cuda")
            lib.dd_stem_wgrad(pool.data_ptr(), desc.data_ptr(), g.data_ptr(), dw.data_ptr(), db.data_ptr(), n, h, w, co, scratch.data_ptr(), stream())
            torch.cuda.synchronize()
            assert scratch[nb // 4:].isnan().all()
            rw, rb = ref_wgrad(stem_input(pool, desc).permute(0, 2, 3, 1), g, 2)
            e = max((maxrel(dw[..., k:k + 3], rw[..., k:k + 3]) for k in (0, 3, 6)), default=0) if kind != "zero" else dw.abs().max().item()
            e = max(e, maxrel(db, rb))
            worst = max(worst, e)
            assert e < 2e-5, (n, h, w, co, kind, e)
    print(f"dd_stem_wgrad: {len(STEM)} shapes x 3 inputs, worst error (max-norm per input group) {worst:.2e}")


# ---------------------------------------------------------------------------------------------------- speed
def timed(fn, reps=30):
    """Median GPU time in ms by stream events (no host time in it)."""
    fn(); fn()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(reps + 1)]
    ev[0].record()
    for e in ev[1:]:
        fn()
        e.record()
    torch.cuda.synchronize()
    t = sorted(a.elapsed_time(b) for a, b in zip(ev, ev[1:]))
    return t[len(t) // 2]


def speed(lib, n, stem=True, cudnn=True):
    from dedup.gpu_gate import Slice
    layers = [(270, 480, 16, 32, 2), (135, 240, 32, 32, 1), (135, 240, 32, 64, 2), (68, 120, 64, 64, 1), (68, 120, 64, 128, 2), (34, 60, 128, 128, 1),
              (68, 120, 32, 48, 2), (68, 120, 48, 48, 1), (68, 120, 48, 96, 2), (34, 60, 96, 96, 1)]
    rows = []
    for h, w, ci, co, s in layers:
        x, g = make(n, h, w, ci, co, s, "relu")
        scratch = torch.empty(lib.dd_wgrad_scratch(n, h, w, ci, co, s) // 4 + 1, device="cuda")
        dw, db = torch.empty(co, 3, 3, ci, device="cuda"), torch.empty(co, device="cuda")
        fn = lambda: lib.dd_conv_wgrad(x.data_ptr(), g.data_ptr(), dw.data_ptr(), db.data_ptr(), n, h, w, ci, co, s, scratch.data_ptr(), stream())
        xc, gc = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last), g.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        cu = lambda: torch.nn.grad.conv2d_weight(xc, (co, ci, 3, 3), gc, stride=s, padding=1)
        sl = Slice(); sl.acquire()
        try:
            t, tc = timed(fn), timed(cu, 15) if cudnn else float("nan")
        finally:
            sl.release()
        gmac = n * cdiv(h, s) * cdiv(w, s) * 9 * ci * co / 1e9
        rows.append((h, w, ci, co, s, t, tc))
        print(f"  {h:4d}x{w:<4d}{ci:4d}->{co:<4d}s{s}  {t:6.3f} ms   cuDNN fp16 {tc:6.3f} ms   {gmac / t:6.1f} TMAC/s   "
              f"{(x.numel() + g.numel()) * 2 / t / 1e6:5.0f} GB/s of unique input", flush=True)
        del x, g, xc, gc, scratch
    if stem:
        pool, desc, wt, bias, g = make_stem(n, 540, 960, 16, "near")
        y = torch.empty_like(g)
        dw, db = torch.empty(16, 3, 3, 9, device="cuda"), torch.empty(16, device="cuda")
        scratch = torch.empty(lib.dd_wgrad_scratch(n, 540, 960, 9, 16, 2) // 4 + 1, device="cuda")
        xc, gc = stem_input(pool, desc).half(), g.permute(0, 3, 1, 2).contiguous()
        wc, bc = wt.permute(0, 3, 1, 2).contiguous(), bias.half()
        xl, gl = xc.contiguous(memory_format=torch.channels_last), gc.contiguous(memory_format=torch.channels_last)
        wl = wc.contiguous(memory_format=torch.channels_last)
        fns = {"stem fwd": (lambda: lib.dd_stem_fwd(pool.data_ptr(), desc.data_ptr(), y.data_ptr(), wt.data_ptr(), bias.data_ptr(), n, 540, 960, 16, stream()),
                            lambda: F.relu_(F.conv2d(xl, wl, bc, 2, 1))),
               "stem wgrad": (lambda: lib.dd_stem_wgrad(pool.data_ptr(), desc.data_ptr(), g.data_ptr(), dw.data_ptr(), db.data_ptr(), n, 540, 960, 16, scratch.data_ptr(), stream()),
                              lambda: torch.nn.grad.conv2d_weight(xl, (16, 9, 3, 3), gl, stride=2, padding=1))}
        sl = Slice(); sl.acquire()
        try:
            for name, (f, c) in fns.items():
                print(f"  {name:12s} 540x960      {timed(f):6.3f} ms   cuDNN fp16 {timed(c, 15):6.3f} ms (input already built, not timed)", flush=True)
        finally:
            sl.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--only", default="")
    ap.add_argument("--lib", default=str(ROOT / "cuda/lib/libdd_wgrad.so"))
    a = ap.parse_args()
    lib = load(a.lib)
    if a.speed:
        speed(lib, a.batch)
    else:
        for name, fn in list(globals().items()):
            if name.startswith("test_") and a.only in name:
                with torch.no_grad():
                    fn(lib)
        print("all passed")
