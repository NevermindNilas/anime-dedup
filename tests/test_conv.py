"""Parity of cuda/conv.cu with PyTorch, and (with --bench, under the GPU lock) its speed against cuDNN.

    python tests/test_conv.py            parity
    python tests/test_conv.py --bench    ms per layer at batch 48
"""
import argparse
import ctypes
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
P, I = ctypes.c_void_p, ctypes.c_int
LIB = ctypes.CDLL(str(ROOT / "cuda/lib/libdd_conv.so"))
LIB.dd_conv_fwd.argtypes = [P, P, P, P, P, I, I, I, I, I, I, I, P]
LIB.dd_conv_bwd.argtypes = [P, P, P, P, P, I, I, I, I, I, I, P]
LIB.dd_conv_fwd_bits.argtypes = [P, P, P, P, P, I, P, I, I, I, I, I, I, P]
LIB.dd_conv_bwd_bits.argtypes = LIB.dd_conv_bwd.argtypes
for _f in (LIB.dd_conv_fwd, LIB.dd_conv_bwd, LIB.dd_conv_fwd_bits, LIB.dd_conv_bwd_bits):
    _f.restype = None
DEV = "cuda"


def ptr(t):
    return None if t is None else t.data_ptr()


def stream():
    return torch.cuda.current_stream().cuda_stream


def out_size(h, w, s):
    return -(-h // s), -(-w // s)


def fwd(x, w, bias=None, add=None, relu=True, stride=1, out=None, bits=None):
    """x [N,H,W,Cin] fp16, w [Cout,3,3,Cin] fp16, bias [Cout] fp32, add like the output; bits: uint8 [N,H,W,Cin/8], receives x > 0."""
    n, h, wd, ci = x.shape
    co = w.shape[0]
    y = out if out is not None else torch.empty(n, *out_size(h, wd, stride), co, dtype=torch.half, device=DEV)
    if bits is None:
        LIB.dd_conv_fwd(ptr(x), ptr(y), ptr(w), ptr(bias), ptr(add), int(relu), n, h, wd, ci, co, stride, stream())
    else:
        LIB.dd_conv_fwd_bits(ptr(x), ptr(y), ptr(w), ptr(bias), ptr(add), int(relu), ptr(bits), n, h, wd, ci, co, stride, stream())
    return y


def bwd(g, w, h, wd, mask=None, add=None, stride=1, out=None, bits=None):
    n = g.shape[0]
    co, ci = w.shape[0], w.shape[3]
    dx = out if out is not None else torch.empty(n, h, wd, ci, dtype=torch.half, device=DEV)
    if bits is None:
        LIB.dd_conv_bwd(ptr(g), ptr(dx), ptr(w), ptr(mask), ptr(add), n, h, wd, ci, co, stride, stream())
    else:
        LIB.dd_conv_bwd_bits(ptr(g), ptr(dx), ptr(w), ptr(bits), ptr(add), n, h, wd, ci, co, stride, stream())
    return dx


def ref_fwd(x, w, bias, add, relu, stride):
    y = F.conv2d(x.permute(0, 3, 1, 2).double(), w.permute(0, 3, 1, 2).double(), None if bias is None else bias.double(), stride, 1).permute(0, 2, 3, 1)
    if add is not None:
        y = y + add.double()
    return F.relu(y) if relu else y


def ref_bwd(g, w, h, wd, mask, add, stride):
    n, ci = g.shape[0], w.shape[3]
    d = torch.nn.grad.conv2d_input((n, ci, h, wd), w.permute(0, 3, 1, 2).double(), g.permute(0, 3, 1, 2).double(), stride, 1).permute(0, 2, 3, 1)
    if add is not None:
        d = d + add.double()
    return d * (mask > 0) if mask is not None else d


def ulp_error(got, ref):
    """Largest error in units of the fp16 spacing at max(|ref|, 2^-4): 0.5 is perfect rounding, fp32 accumulation adds a little."""
    if not torch.isfinite(got).all():
        return float("inf")
    e = torch.floor(torch.log2(ref.abs().clamp_min(2.0 ** -4)))
    return ((got.double() - ref).abs() / torch.exp2(e - 10)).max().item()


GUARD = 4096


def guarded(shape):
    """A tensor inside a larger buffer filled with a pattern, to notice writes outside of it."""
    n = 1
    for s in shape:
        n *= s
    buf = torch.full((n + 2 * GUARD,), 1234.0, dtype=torch.half, device=DEV)
    return buf, buf[GUARD:GUARD + n].view(shape)


def guard_ok(buf):
    return bool((buf[:GUARD] == 1234).all() and (buf[-GUARD:] == 1234).all())


S1 = [16, 32, 48, 64, 96, 112, 128]
S2 = [(16, 16), (16, 32), (16, 48), (16, 64), (32, 32), (32, 48), (32, 64), (32, 96), (48, 64), (48, 96), (48, 128), (64, 64), (64, 96), (64, 112), (64, 128), (96, 96), (96, 128)]
LIMIT = 0.75                                                         # ulp


def cases():
    for c in S1:
        yield c, c, 1
    for a, b in S2:
        yield a, b, 2


def check(ci, co, s, n, h, w, full=True, seed=0, scale=1.0):
    gen = torch.Generator(DEV).manual_seed(seed)
    rnd = lambda *sh: torch.randn(*sh, generator=gen, device=DEV)
    oh, ow = out_size(h, w, s)
    x = (rnd(n, h, w, ci) * scale).half()
    wt = (rnd(co, 3, 3, ci) * (9 * ci) ** -0.5).half()
    bias = rnd(co) if full else None
    add = (rnd(n, oh, ow, co) * scale).half() if full else None
    errs = []
    for relu in (True, False):
        buf, y = guarded((n, oh, ow, co))
        fwd(x, wt, bias, add, relu, s, out=y)
        errs.append(ulp_error(y, ref_fwd(x, wt, bias, add, relu, s)))
        assert guard_ok(buf), "fwd writes outside of y"
    g = (rnd(n, oh, ow, co) * scale).half()
    mask = F.relu(rnd(n, h, w, ci)).half() if full else None
    if full:
        mask.view(-1)[::7] = -0.0                                    # negative zero and tiny positive values decide the mask correctly
        mask.view(-1)[3::11] = 6e-8
    dadd = (rnd(n, h, w, ci) * scale).half() if full else None
    buf, dx = guarded((n, h, w, ci))
    bwd(g, wt, h, w, mask, dadd, s, out=dx)
    errs.append(ulp_error(dx, ref_bwd(g, wt, h, w, mask, dadd, s)))
    assert guard_ok(buf), "bwd writes outside of dx"
    if full:                                                         # the variants with a bit mask give identical results
        size = n * h * w * (ci // 8)
        raw = torch.full((size + 256,), 0xA5, dtype=torch.uint8, device=DEV)
        bits = raw[128:128 + size].view(n, h, w, ci // 8)
        y2 = fwd(mask, wt, bias, add, True, s, bits=bits)
        assert torch.equal(y2, fwd(mask, wt, bias, add, True, s))
        want = ((mask > 0).view(n, h, w, ci // 8, 8) * (1 << torch.arange(8, device=DEV))).sum(-1)
        assert torch.equal(bits.long(), want), f"x > 0 bits are wrong, {ci}->{co} s{s} {n}x{h}x{w}"
        assert (raw[:128] == 0xA5).all() and (raw[-128:] == 0xA5).all(), "bits written outside"
        assert torch.equal(bwd(g, wt, h, w, None, dadd, s, bits=bits), dx), "bit mask and fp16 mask differ"
    return max(errs[:2]), errs[2]


def test_random():
    worst = [0, 0]
    for ci, co, s in cases():
        for n, h, w, full in ((2, 35, 61, True), (1, 34, 60, False), (3, 17, 32, True), (1, 1, 1, True), (1, 2, 19, False), (1, 68, 5, True)):
            f, b = check(ci, co, s, n, h, w, full, seed=h * w + ci)
            worst = [max(worst[0], f), max(worst[1], b)]
            assert f < LIMIT and b < LIMIT, f"{ci}->{co} s{s} {n}x{h}x{w} full={full}: forward {f:.3f} backward {b:.3f} ulp"
    print(f"random input, {len(S1) + len(S2)} channel/stride combinations x 6 sizes: worst error {worst[0]:.3f} ulp forward, {worst[1]:.3f} ulp backward (0.5 = exact rounding)")


def test_net_sizes():
    worst = [0, 0]
    for h, w, ci, co, s in LAYERS:
        f, b = check(ci, co, s, 2, h, w)
        worst = [max(worst[0], f), max(worst[1], b)]
        assert f < LIMIT and b < LIMIT, f"{ci}->{co} s{s} {h}x{w}: {f:.3f} {b:.3f} ulp"
    print(f"network layer sizes: worst error {worst[0]:.3f} ulp forward, {worst[1]:.3f} ulp backward")


def test_degenerate():
    for ci, co, s in cases():
        x = torch.zeros(1, 19, 33, ci, dtype=torch.half, device=DEV)
        w = torch.randn(co, 3, 3, ci, device=DEV).half()
        bias = torch.randn(co, device=DEV)
        y = fwd(x, w, bias, None, True, s)
        assert torch.equal(y, F.relu(bias).half().expand_as(y)), "all-zero input must give relu(bias)"
        assert not bwd(torch.zeros_like(y), w, 19, 33, x + 1, None, s).any()
        g = torch.randn_like(y)
        assert not bwd(g, w, 19, 33, x, None, s).any(), "all-zero mask must give a zero gradient"
        # <conv(x), g> = <x, conv^T(g)> exactly representable: small integers
        xi, wi, gi = (torch.randint(-2, 3, t.shape, device=DEV).half() for t in (x, w, y))
        lhs = (fwd(xi, wi, None, None, False, s).double() * gi.double()).sum()
        rhs = (bwd(gi, wi, 19, 33, None, None, s).double() * xi.double()).sum()
        assert lhs == rhs, f"adjoint test failed for {ci}->{co} s{s}: {lhs} {rhs}"
        x[0, 5, 7, 3] = float("nan")                                 # a NaN must not be hidden by the ReLU
        nan = fwd(x, w, None, None, True, s).isnan().any(-1)[0]
        want = F.conv2d(x[..., 3:4].permute(0, 3, 1, 2).float(), torch.ones(1, 1, 3, 3, device=DEV), None, s, 1).isnan()[0, 0]
        assert torch.equal(nan, want), "NaN is not propagated like in PyTorch"
    print("degenerate inputs, NaN propagation and exact adjoint identity: ok")


LAYERS = [(270, 480, 16, 32, 2), (135, 240, 32, 32, 1), (135, 240, 32, 64, 2), (68, 120, 64, 64, 1), (68, 120, 64, 128, 2), (34, 60, 128, 128, 1)]


def bench(n=48, torch_too=True):
    """Best of 8 groups of 3 calls per kernel, all inside one GPU slice; other processes can still disturb single groups, hence the minimum."""
    from dedup.gpu_gate import Slice

    def timed(f, groups=8, reps=3):
        f(); f()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(groups + 1)]
        ev[0].record()
        for e in ev[1:]:
            for _ in range(reps):
                f()
            e.record()
        torch.cuda.synchronize()
        return min(a.elapsed_time(b) for a, b in zip(ev, ev[1:])) / reps

    peak_mac, peak_mem = 82 * 512 * 1.695e9, 936e9                   # RTX 3090: 512 fp16 multiply-adds per SM and clock at the boost clock; GDDR6X
    rows = []
    cl = torch.channels_last
    nchw = lambda t: None if t is None else t.permute(0, 3, 1, 2).contiguous(memory_format=cl)
    sl = Slice()
    sl.acquire()
    big = torch.zeros(n * 270 * 480 * 16, dtype=torch.half, device=DEV)
    big2 = torch.empty_like(big)
    copy = 4 * big.numel() / timed(lambda: big2.copy_(big)) * 1e3
    del big, big2
    for h, w, ci, co, s in LAYERS:
        oh, ow = out_size(h, w, s)
        x = F.relu(torch.randn(n, h, w, ci, device=DEV)).half()
        g, y = torch.randn(n, oh, ow, co, device=DEV).half(), torch.empty(n, oh, ow, co, device=DEV, dtype=torch.half)
        dx = torch.empty_like(x)
        wt = (torch.randn(co, 3, 3, ci, device=DEV) * (9 * ci) ** -0.5).half()
        bias = torch.randn(co, device=DEV)
        add, dadd = (torch.randn_like(g), torch.randn_like(x)) if s == 1 else (None, None)
        bits = torch.empty(n, h, w, ci // 8, dtype=torch.uint8, device=DEV)
        nx, ng, r = x.numel(), g.numel(), int(s == 1)
        macs = n * oh * ow * 9 * ci * co
        res = {"fwd": (timed(lambda: fwd(x, wt, bias, add, True, s, out=y)), nx + ng * (1 + r)),
               "fwd_bits": (timed(lambda: fwd(x, wt, bias, add, True, s, out=y, bits=bits)), nx * 17 / 16 + ng * (1 + r)),
               "bwd": (timed(lambda: bwd(g, wt, h, w, x, dadd, s, out=dx)), ng + nx * (2 + r)),
               "bwd_bits": (timed(lambda: bwd(g, wt, h, w, None, dadd, s, out=dx, bits=bits)), ng + nx * (17 / 16 + r))}
        ref = {}
        if torch_too:
            del y, dx
            xt, gt, at, dt, wtt, bh = nchw(x), nchw(g), nchw(add), nchw(dadd), wt.permute(0, 3, 1, 2).contiguous(memory_format=cl), bias.half()

            def torch_fwd():
                v = F.conv2d(xt, wtt, bh, s, 1)
                return F.relu_(v if at is None else v.add_(at))

            def torch_bwd():
                v = torch.nn.grad.conv2d_input(xt.shape, wtt, gt, s, 1)
                return (v if dt is None else v.add_(dt)).mul_(xt > 0)
            ref = {"fwd": timed(torch_fwd, 4), "bwd": timed(torch_bwd, 4)}
            del xt, gt, at, dt
        for k, (t, vals) in res.items():
            rows.append((f"{h}x{w} {ci}->{co} s{s}", k, t, ref.get(k[:3], float("nan")), macs, vals * 2))
        x = g = y = dx = add = dadd = bits = None
        torch.cuda.empty_cache()
    sl.release()
    print(f"batch {n}; 100% = {peak_mac / 1e12:.1f} T MAC/s (tensor cores), {peak_mem / 1e9:.0f} GB/s (memory; a plain device copy reaches {copy / peak_mem * 100:.0f}%)\n"
          f"{'layer':22s}{'pass':10s}{'ours ms':>9s}{'cuDNN ms':>10s}{'x':>6s}{'tensor':>8s}{'memory':>8s}{'limit ms':>10s}")
    tot = {}
    for name, k, t, tt, macs, by in rows:
        lim = max(macs / peak_mac, by / copy) * 1e3
        a = tot.setdefault(k, [0, 0, 0])
        a[0] += t; a[1] += tt; a[2] += lim
        print(f"{name:22s}{k:10s}{t:9.3f}{tt:10.3f}{tt / t:6.2f}{macs / t * 1e3 / peak_mac * 100:7.0f}%{by / t * 1e3 / peak_mem * 100:7.0f}%{lim:10.3f}")
    for k, a in tot.items():
        print(f"{'sum':22s}{k:10s}{a[0]:9.3f}{a[1]:10.3f}{a[1] / a[0]:6.2f}{'':16s}{a[2]:10.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--no-torch", action="store_true")
    a = ap.parse_args()
    if a.bench:
        bench(a.batch, torch_too=not a.no_torch)
    else:
        t0 = time.time()
        test_random(); test_net_sizes(); test_degenerate()
        print(f"all passed in {time.time() - t0:.1f} s")
