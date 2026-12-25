"""TrainEngine against PyTorch on the same samples.

    python -m tests.test_engine            gradients of one step and 200 training steps (small, no GPU lock)
    python -m tests.test_engine speed [48] steps/s and time per kernel against PyTorch fp16 autocast (takes the GPU lock)
    ... standins | dd_conv_fwd ...         run the engine on the PyTorch stand-ins instead of the conv/wgrad kernels, or of single ones
"""
import sys
import time
import torch
import torch.nn.functional as F
from dedup.engine import SIG, TrainEngine, have
from dedup.model_v3 import DedupNetV3, WSConv
from tests import standins
from tests.standins import cell_labels, network_input
from tests.test_head import head_forward, losses

dev = "cuda"
CONFIGS = [((16, 32, 64, 128), (1, 2, 2)), ((16, 32, 64, 128), (1, 1, 2))]
SIZES = [(540, 960), (480, 854), (360, 640)]


def make_pool(H, W, scenes, seed=0):
    """Drawn scenes: flat shapes with dark outlines on a soft background, four frames each: the scene, the same picture encoded again (small
    noise), a moved shape, a small local change. Returns pool, label maps and the list of (slot a, slot b, label slot)."""
    g = torch.Generator(dev).manual_seed(seed + H); r = lambda *s: torch.rand(s, generator=g, device=dev)
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    gh, gw = -(-H // 16), -(-W // 16); pool, labels, pairs = [], [], []

    def shape(img, cy, cx, ry, rx, col, line):
        q = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
        img = torch.where(q < 1, col.view(3, 1, 1), img)
        return torch.where((q - 1).abs() < line, torch.full_like(img, 25.0), img)

    for _ in range(scenes):
        base = F.interpolate(r(1, 3, 4, 6) * 200 + 25, (H, W), mode="bicubic", align_corners=False)[0]
        items = [(float(r(1)) * H, float(r(1)) * W, 15 + float(r(1)) * H / 4, 15 + float(r(1)) * W / 5, r(3) * 255, 0.05) for _ in range(12)]
        img = base
        for it in items: img = shape(img, *it)
        moved = base; dy, dx = 3 + float(r(1)) * 12, 3 + float(r(1)) * 12
        for i, it in enumerate(items): moved = shape(moved, *((it[0] + dy, it[1] + dx) + it[2:] if i % 3 == 0 else it))
        cy, cx = float(r(1)) * H, float(r(1)) * W
        small = shape(img, cy, cx, 9.0, 14.0, r(3) * 255, 0.2)
        noisy = lambda t, a: (t + a * torch.randn(t.shape, generator=g, device=dev) + 1.5 * F.interpolate(torch.randn((1, 3, gh, gw), generator=g, device=dev), (H, W))[0]).round().clamp(0, 255)
        frames = [noisy(img, 0.6), noisy(img, 1.2), noisy(moved, 0.8), noisy(small, 0.8)]; clean = [img, img, moved, small]
        s0 = len(pool)
        for f in frames: pool.append(torch.cat([f, torch.zeros_like(f[:1])]).permute(1, 2, 0).to(torch.uint8))
        for a, b in ((0, 1), (0, 2), (0, 3), (1, 1), (1, 3)):
            d = (clean[a] - clean[b]).abs().amax(0)[None, None]
            e = F.max_pool2d(F.pad(d, (0, gw * 16 - W, 0, gh * 16 - H)), 16)[0, 0]
            pairs.append((s0 + a, s0 + b, len(labels))); labels.append((e / 8 + 0.1 * r(gh, gw)).half())
    return torch.stack(pool), torch.stack(labels), pairs


def draw(pairs, N, H, W, g):
    """A descriptor batch: random pairs, swap and the flips that the cell grid allows."""
    p = torch.tensor(pairs, dtype=torch.int32); i = torch.randint(0, len(p), (N,), generator=g)
    d = torch.zeros(N, 8, dtype=torch.int32); d[:, :3] = p[i]
    f = torch.randint(0, 8, (N,), generator=g, dtype=torch.int32)
    d[:, 3] = f & (4 | (1 if W % 16 == 0 else 0) | (2 if H % 16 == 0 else 0))
    return d.to(dev)


def loss_of(net, pool, desc, labels, cell_w=0.5, amp=False):
    a, b = network_input(pool, desc)
    if amp:
        a, b = (t.contiguous(memory_format=torch.channels_last) for t in (a, b))
        with torch.autocast("cuda", dtype=torch.float16): lg, cell = net(a, b)
    else: lg, cell = net(a, b)
    return losses(lg.float(), cell.float(), cell_labels(labels, desc), cell_w) + (lg, cell)


class Value(torch.autograd.Function):
    """Replaces the value of t, passes the gradient on."""
    @staticmethod
    def forward(ctx, t, v): return v.clone()
    @staticmethod
    def backward(ctx, g): return g, None


def forward_on(net, a, b, acts, errs):
    """DedupNetV3.forward in fp32 whose activations are replaced, layer by layer, by the engine's (after comparing them). All ReLU masks and winners of
    a maximum then are the engine's, so its gradients must agree with autograd up to the rounding of the gradients themselves."""
    half = lambda t: Value.apply(t, t.half().float()); it = iter(acts)

    def take(name, t):
        v = next(it); errs[name] = rel(v, t.detach()); return Value.apply(t, v)

    conv = lambda m, x: F.conv2d(x, half(m.effective()), m.bias, m.stride, 1)
    d = (b - a) * net.diff_gain; x = half(torch.cat([a, d, d.abs()], 1))
    for name, down, stage in (("c1", net.c1, []), ("c2", net.c2, net.s4), ("d8", net.d8, net.s8), ("d16", net.d16, net.s16)):
        x = take(name, F.relu(conv(down, x)))
        for i, bl in enumerate(stage):
            h = take(f"{name}+{i}.a", F.relu(conv(bl.a, x))); x = take(f"{name}+{i}.b", F.relu(x + conv(bl.b, h)))
    return head_forward(net, x)


def activations(eng, H, W, N):
    out, o = [], 0
    for _, (h, w, c), n in eng._activations(H, W, N)[0]: out.append(eng.arena[o:o + n].view(N, h, w, c).float().permute(0, 3, 1, 2)); o += n
    return out


def fresh(width, blocks, seed=0):
    torch.manual_seed(seed); net = DedupNetV3(width, blocks).to(dev)
    with torch.no_grad():                                      # what starts at zero would hide errors
        net.ctx.weight.normal_(0, 0.02)
        for m in net.modules():
            if isinstance(m, WSConv): m.bias.normal_(0, 0.1)
    return net


def rel(a, b): return float((a - b).norm() / b.norm().clamp_min(1e-20))


def test_grads(N=6, tol=5e-3):
    """Every parameter gradient against fp32 autograd: strictly on the engine's own activations (see forward_on), and against a plain fp32 step,
    where fp16 alone moves gradients (another cell wins a maximum); PyTorch's own autocast shows by how much."""
    for width, blocks, sizes in [(w, b, SIZES) for w, b in CONFIGS] + [((16, 32, 48, 96), (1, 1, 1), [(540, 1296), (272, 480)])]:
        net = fresh(width, blocks); eng = TrainEngine(net, N, sizes, standins=standins, loss_scale=65536.0)
        for H, W in sizes:
            for n in (N, 1):
                pool, labels, pairs = make_pool(H, W, 5); desc = draw(pairs, n, H, W, torch.Generator().manual_seed(H + n))

                def grads(scale, fn):
                    net.zero_grad(); r = fn(); (r[0] * scale).backward()
                    return [t.detach() for t in r], {k: p.grad / scale for k, p in net.named_parameters()}

                eng.backward(pool, desc, labels); got = eng.grads(); st = eng.state[11:14].tolist(); fe = {}; acts = activations(eng, H, W, n)
                full, ref = grads(1, lambda: loss_of(net, pool, desc, labels)); _, amp = grads(4096, lambda: loss_of(net, pool, desc, labels, amp=True))
                r16, g16 = grads(1, lambda: loss_of(lambda a, b: forward_on(net, a, b, acts, fe), pool, desc, labels))
                tot = lambda d, r: (sum(float((d[k] - r[k]).square().sum()) for k in r) / sum(float(r[k].square().sum()) for k in r)) ** 0.5
                e16, e32, ea = ({k: rel(d[k], r[k]) for k in r} for d, r in ((got, g16), (got, ref), (amp, ref)))
                k = max(e16, key=e16.get); dl = float((eng.logits[:n] - r16[3]).abs().max())
                print(f"grads {width[3]} {blocks} {H}x{W} N={n}: activations {max(fe.values()):.1e}  loss {st[0]:.6f} (fp32 {float(full[0]):.6f})  logits +-{dl:.1e}  all grads {tot(got, g16):.1e}, worst tensor {k} {e16[k]:.1e}"
                      f"   | against a plain fp32 step: all {tot(got, ref):.1e} worst {max(e32.values()):.1e}, autocast: all {tot(amp, ref):.1e} worst {max(ea.values()):.1e}", flush=True)
                assert max(fe.values()) < 5e-4, fe                 # one rounding to fp16: 2^-11 at most
                for a, b in zip(st, r16): assert abs(a - float(b)) < 1e-5 * float(b) + 1e-6, (st, r16[:3])
                bad = {q: e for q, e in e16.items() if not e < tol * (4 if q.endswith("bias") else 1)}    # bias gradients are sums that nearly cancel
                assert not bad and dl < 1e-5, (bad, dl)
                assert tot(got, ref) < max(0.05 if n > 1 else 0.3, 3 * tot(amp, ref))   # with one sample a single changed winner weighs a lot
                assert torch.equal(eng.evaluate(pool, desc, labels, ema=False)[0], eng.logits[:n])
        del eng, net


def torch_optimizer(net, lr, wd=1e-2):
    ps = list(net.parameters())
    return torch.optim.AdamW([dict(params=[p for p in ps if p.ndim > 1], weight_decay=wd), dict(params=[p for p in ps if p.ndim < 2], weight_decay=0.0)], lr=lr, fused=True)


def test_curve(steps=200, N=16, H=360, W=640, lr=2e-3):
    pool, labels, pairs = make_pool(H, W, 24, seed=5); width, blocks = (16, 32, 64, 128), (1, 1, 2)
    import math
    sched = lambda s: lr * min(1, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * s / steps))
    descs = [draw(pairs, N, H, W, torch.Generator().manual_seed(1000 + s)) for s in range(steps)]
    net0 = fresh(width, blocks, 3); eng = TrainEngine(net0, N, [(H, W)], standins=standins, loss_scale=1024.0, ema=0.98)
    for s in range(steps): eng.step(pool, descs[s], labels, sched(s))
    rows = eng.metrics(wait=True); ours = torch.tensor([r["loss"] for r in rows]); assert len(rows) == steps and rows[-1]["skipped"] == 0, rows[-1]
    curves = {}
    for amp in (False, True):
        net = fresh(width, blocks, 3); opt = torch_optimizer(net, lr); c = []
        for s in range(steps):
            for g in opt.param_groups: g["lr"] = sched(s)
            opt.zero_grad(); l = loss_of(net, pool, descs[s], labels, amp=amp)[0]; (l * 1024).backward()
            for p in net.parameters(): p.grad /= 1024
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); c.append(l.detach())
        curves[amp] = torch.stack(c).cpu()
    ref, au = curves[False], curves[True]
    for a, b in ((0, 5), (5, 20), (20, 50), (50, 100), (100, 150), (150, 200)):
        print(f"curve steps {a:3d}-{b:3d}: engine {ours[a:b].mean():.5f}  fp32 {ref[a:b].mean():.5f}  autocast {au[a:b].mean():.5f}   mean |diff| to fp32: engine {(ours - ref)[a:b].abs().mean():.1e}  autocast {(au - ref)[a:b].abs().mean():.1e}")
    assert (ours - ref)[:5].abs().max() < 2e-3 and float((ours - ref).abs().mean()) < max(2.5 * float((au - ref).abs().mean()), 0.01)
    assert ours[-50:].mean() < 0.6 * ours[:10].mean(), "the engine does not learn"
    try: TrainEngine(fresh((16, 32, 64, 120), (1, 0, 0)), 2, [(H, W)]); raise AssertionError("a width without kernels was accepted")
    except ValueError as e: print("refused:", e)
    # save, restore, continue: bit-identical to not stopping
    s = eng.save_state(); more = descs[:5]
    for d in more: eng.step(pool, d, labels, 1e-3)
    a = eng.p.clone(); ea = eng.ema.clone(); e2 = TrainEngine(net0, N, [(H, W)], standins=standins, ema=0.98); e2.load_state(s)
    for d in more: e2.step(pool, d, labels, 1e-3)
    assert torch.equal(a, e2.p) and torch.equal(ea, e2.ema), "restored engine differs"
    # the EMA in a plain DedupNetV3 gives the logits of evaluate()
    net.load_state_dict(e2.state_dict(ema=True)); 
    with torch.no_grad(): r = loss_of(net, pool, descs[0], labels)[3]
    assert rel(e2.evaluate(pool, descs[0])[0], r) < 1e-2
    # an overflowing loss scale skips the step and is reported
    e2.state[0] = 1e30; p = e2.p.clone(); e2.step(pool, descs[0], labels, 1e-3); r = e2.metrics(wait=True)[-1]
    assert r["bad"] == 1 and torch.equal(p, e2.p) and float(e2.state[0]) < 1e30


def test_loop(steps=120, N=16):
    """Like a trainer: frame sizes alternate, the last batch of an evaluation is smaller, metrics are polled and never waited for."""
    sizes = [(540, 960), (360, 640), (480, 854)]; data = [make_pool(H, W, 8, seed=9) for H, W in sizes]; g = torch.Generator().manual_seed(4)
    eng = TrainEngine(fresh((16, 32, 64, 128), (1, 1, 2), 7), N, sizes, standins=standins, ema=0.9, growth=50); rows = []; used = torch.cuda.memory_allocated()
    for s in range(steps):
        i = s % 3; pool, labels, pairs = data[i]; eng.step(pool, draw(pairs, N, *sizes[i], g), labels, 2e-3)
        if s % 10 == 9: rows += eng.metrics()
        if s == 60:
            d = draw(pairs, 5, *sizes[i], g); lg, y = eng.evaluate(pool, d, labels); assert lg.shape == (5,) and torch.isfinite(lg).all()
    late = len(rows); rows += eng.metrics(wait=True)
    assert [r["step"] for r in rows] == list(range(1, steps + 1)) and [r["t"] + r["skipped"] for r in rows] == list(range(1, steps + 1)), "metrics lost or repeated"
    assert torch.cuda.memory_allocated() - used < 2 ** 20, "the engine allocates while it runs"
    first, last = (sum(r["loss"] for r in q) / len(q) for q in (rows[:6], rows[-12:]))
    print(f"loop: loss {first:.3f} -> {last:.3f}, {late} of {steps} steps reported before the end, loss scale {rows[-1]['scale']:.0f}, skipped {rows[-1]['skipped']}")
    assert last < 0.3 * first


PEAK_TMAC, PEAK_GB = 69.3, 868.0     # RTX 3090, measured: nothing but mma.sync f16 x f16 -> f32 on all SMs; a large copy (read + write)


def speed(H=540, W=960, secs=2.5):
    """floor: the time the step would take if every kernel ran at the measured peak of the tensor cores or of the memory, whichever is later."""
    from dedup.gpu_gate import Slice
    batches = [int(a) for a in sys.argv if a.isdigit()] or [48, 64]
    sl = Slice(); torch.backends.cudnn.benchmark = True
    for width, blocks in CONFIGS:
        for N in batches:
            net = fresh(width, blocks); eng = TrainEngine(net, N, [(H, W)], standins=standins)
            pool, labels, pairs = make_pool(H, W, 16); ds = [draw(pairs, N, H, W, torch.Generator().manual_seed(s)) for s in range(8)]
            net2 = fresh(width, blocks).to(memory_format=torch.channels_last); opt = torch_optimizer(net2, 1e-3); sc = torch.amp.GradScaler("cuda")

            def torch_step(d):
                opt.zero_grad(set_to_none=True); l = loss_of(net2, pool, d, labels, amp=True)[0]
                sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net2.parameters(), 5.0); sc.step(opt); sc.update()

            def rate(fn, warm, k=12):                       # best of several short runs of k steps: other programs share this GPU
                for i in range(warm): fn(ds[i % 8])
                best, t0 = 1e9, time.perf_counter()
                while time.perf_counter() - t0 < secs:
                    torch.cuda.synchronize(); t = time.perf_counter()
                    for i in range(k): fn(ds[i % 8])
                    host = time.perf_counter() - t; torch.cuda.synchronize(); el = (time.perf_counter() - t) / k
                    if el < best: best, h = el, host / k
                return 1 / best, h * 1e3

            sl.acquire()
            try:
                e, eh = rate(lambda d: eng.step(pool, d, labels, 1e-3), 12); prof = eng.profile(pool, ds[0], labels)
                v, _ = rate(lambda d: eng.evaluate(pool, d, labels), 3)
                try: t, _ = rate(torch_step, 5)
                except torch.OutOfMemoryError: t = float("nan")         # others fill the memory: no reference this time
            finally: sl.release()
            print(f"\n{blocks} batch {N} {H}x{W}: engine {e:.1f} steps/s = {e * N:.0f} pairs/s (host {eh:.2f} ms/step)   PyTorch autocast {t:.1f} steps/s = {t * N:.0f} pairs/s   x{e / t:.2f}   evaluate {v * N:.0f} pairs/s")
            g = {}
            for k, (ms, mac, mb) in prof.items():
                q = g.setdefault(k.split()[-1] if " " in k else "rest", [0, 0, 0]); q[0] += ms; q[1] += mac; q[2] += mb
            tot = sum(q[0] for q in prof.values()); floor = sum(max(mac / PEAK_TMAC, mb / PEAK_GB) for _, mac, mb in prof.values())
            print(f"  sum of kernels {tot:.2f} ms, floor {floor:.2f} ms ({floor / tot:.0%} of the hardware limit)   " + "   ".join(f"{k} {ms:.2f} ms ({mac / ms:.0f} TMAC/s, {mb / ms:.0f} GB/s)" if mac else f"{k} {ms:.2f} ms" for k, (ms, mac, mb) in g.items()))
            if N == batches[0]:
                for k, (ms, mac, mb) in sorted(prof.items(), key=lambda q: -q[1][0]): print(f"    {k:14s} {ms:.3f} ms" + (f"  {mac / ms:6.1f} TMAC/s  {mb / ms:5.0f} GB/s  {max(mac / PEAK_TMAC, mb / PEAK_GB) / ms:4.0%}" if mac else ""), flush=True)
            del eng, net, net2, opt, pool; torch.cuda.empty_cache()


if __name__ == "__main__":
    standins.FORCE = {k for k, (p, _) in SIG.items() if p != "head" and ("standins" in sys.argv or k in sys.argv)}
    print("stand-ins used for:", sorted(k for k, (p, _) in SIG.items() if k in standins.FORCE or not have(p, k)))
    if "speed" in sys.argv: speed()
    else:
        if "curve" not in sys.argv: test_grads()
        if "grads" not in sys.argv: test_curve(); test_loop()
        print("test_engine ok")
