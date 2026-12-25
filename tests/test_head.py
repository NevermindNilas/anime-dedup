"""cuda/head.cu against PyTorch autograd: head, weight standardization, optimizer.   python -m tests.test_head"""
import ctypes as C
import sys
import torch
import torch.nn.functional as F
from dedup.engine import LOG_CAP, SIG, STATE, STATE_INT, lib
from dedup.model_v3 import DedupNetV3, WSConv
from tests.standins import cell_labels

dev, P = "cuda", C.c_void_p
stream = P(torch.cuda.current_stream().cuda_stream)
worst = {}


def call(name, *a):
    fn = getattr(lib("head"), name); fn.restype = None; fn.argtypes = SIG[name][1] + [P]
    fn(*[t.data_ptr() if isinstance(t, torch.Tensor) else t for t in a], stream)


def check(group, name, got, ref, tol, floor=1e-12):
    got, ref = got.detach().float().reshape(-1), ref.detach().float().reshape(-1)
    e = float((got - ref).abs().max() / ref.abs().max().clamp_min(floor))
    worst[group] = max(worst.get(group, 0), e)
    if not e <= tol: raise AssertionError(f"{group}: {name} differs by {e:.2e} (tolerance {tol:.0e})")


def bal_bce(logit, y, valid):                                  # train_full.py
    l = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    pos = (valid & (y > 0.5)).float(); neg = (valid & (y < 0.5)).float()
    return 0.5 * ((l * pos).sum() / pos.sum().clamp_min(1) + (l * neg).sum() / neg.sum().clamp_min(1))


def losses(logit, cell, e, cell_w):
    cs = e.flatten(1).amax(1)
    lf = bal_bce(logit, (cs > 2.5).float(), (cs > 2.5) | (cs < 0.35))
    lc = bal_bce(cell.squeeze(1), (e > 2.5).float(), (e > 2.5) | (e < 0.35))
    return lf + cell_w * lc, lf, lc


def head_forward(net, f):                                      # second half of DedupNetV3.forward
    m = f.mean((2, 3))
    if net.ctx is not None: f = F.relu(f + net.ctx(m)[:, :, None, None])
    cell = net.cell(f); cm = cell.flatten(1)
    g = torch.cat([f.amax((2, 3)), m, cm.amax(1, keepdim=True), cm.mean(1, keepdim=True)], 1)
    return net.fc2(F.relu(net.fc1(g))).squeeze(1), cell


def test_head(N, gh, gw, c, ctx, kind, hd=64, scale=1024.0, cell_w=0.5):
    torch.manual_seed(N * 1000 + gh + c)
    net = DedupNetV3((16, 32, 64, c), (0, 0, 0), hd, ctx).to(dev)
    with torch.no_grad():
        if ctx: net.ctx.weight.normal_(0, 0.03); net.ctx.bias.normal_(0, 0.1)
        net.fc1.bias.normal_(0, 0.1)
    f = torch.randn(N, gh, gw, c, device=dev).relu()
    if kind == "zero": f.zero_()
    if kind == "ties": f = (f * 2).round() / 2                  # many equal maxima: the gradient is shared between them
    f = f.half()
    lcap = N + 3
    lab = torch.rand(lcap, gh, gw, device=dev) * 0.3
    lab[torch.arange(lcap) % 2 == 0] += (torch.rand(lcap, gh, gw, device=dev) < 0.05)[torch.arange(lcap) % 2 == 0] * 6.0
    lab[torch.arange(lcap) % 5 == 3, 0, 0] = 1.0                # undecided
    if kind == "undecided": lab.fill_(1.0)
    lab = lab.half()
    desc = torch.zeros(N, 8, dtype=torch.int32, device=dev)
    desc[:, 2] = torch.randperm(lcap, device=dev)[:N]; desc[:, 3] = torch.randint(0, 8, (N,), device=dev)
    z = lambda *s: torch.full(s, float("nan"), device=dev)
    logits, y, cells, df = z(N), z(N), z(N, gh * gw), z(N, gh, gw, c).half()
    state = torch.zeros(len(STATE), device=dev); state[0] = scale
    names = ["ctx.weight", "ctx.bias", "cell.weight", "cell.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
    par = dict(net.named_parameters()); grads = {k: z(*par[k].shape) for k in names if k in par}
    arr = lambda d: C.cast((P * 8)(*[d[k].data_ptr() if k in d else None for k in names]), P)
    lib("head").dd_head_scratch.restype = C.c_size_t
    scratch = z(lib("head").dd_head_scratch(N, gh, gw, c, hd) // 4)
    pp, gg = (P * 8)(*[par[k].data_ptr() if k in par else None for k in names]), (P * 8)(*[grads[k].data_ptr() if k in grads else None for k in names])
    call("dd_head_step", f, df, C.cast(pp, P), C.cast(gg, P), lab, desc, logits, y, cells, state, scratch, N, gh, gw, c, hd, cell_w, 1, 1)
    # reference: f is the output of a ReLU, so its gradient is taken before that ReLU
    pre = f.float().permute(0, 3, 1, 2).clone().requires_grad_()
    lg, cell = head_forward(net, F.relu(pre)); e = cell_labels(lab, desc)
    loss, lf, lc = losses(lg, cell, e, cell_w); (loss * scale).backward()
    st = dict(zip(STATE, state.tolist())); cs = e.flatten(1).amax(1)
    G = f"head {kind}"
    check(G, "logits", logits, lg, 2e-5); check(G, "cells", cells, cell, 2e-5)
    check(G, "frame labels", y, torch.where(cs > 2.5, 1., torch.where(cs < 0.35, 0., -1.)), 0)
    for k, r in (("loss", loss), ("loss_f", lf), ("loss_c", lc)): check(G, k, torch.tensor(st[k]), r.cpu(), 2e-5)
    check(G, "df", df, pre.grad.permute(0, 2, 3, 1), 1.5e-3, 1e-7)
    top = max(float(par[k].grad.abs().max()) for k in grads)
    for k in grads: check(G, "d " + k, grads[k], par[k].grad, 1e-4, max(1e-3 * top, 1e-6))
    if kind == "undecided" and float(df.abs().max()): raise AssertionError("gradient without labels")


def test_ws():
    torch.manual_seed(1)
    convs = [WSConv(9, 16).to(dev), WSConv(64, 128, gain=0.2).to(dev), WSConv(128, 128).to(dev)]
    with torch.no_grad(): convs[0].weight[3] = 0.25; convs[2].weight.mul_(1e-2); convs[1].gain[5] = 0      # constant weights, zero gain
    flat, rows, o = [], [], 0
    n = sum(c.weight.numel() for c in convs); gi = n
    for c in convs:
        fan = c.weight[0].numel(); flat.append(c.weight.detach().permute(0, 2, 3, 1).reshape(-1))
        for _ in range(c.weight.shape[0]): rows.append([o, fan, gi, 0]); o += fan; gi += 1
    p = torch.cat(flat + [c.gain.detach() for c in convs]); rows = torch.tensor(rows, dtype=torch.int32, device=dev)
    eff = torch.empty(n, device=dev, dtype=torch.float16); de = torch.randn(n, device=dev); g = torch.zeros_like(p)
    call("dd_ws_fwd", p, eff, rows, len(rows)); call("dd_ws_bwd", p, de, g, rows, len(rows))
    o, gi = 0, n
    for c in convs:
        k = c.weight.numel(); out, cin = c.weight.shape[:2]; back = lambda t: t[o:o + k].view(out, 3, 3, cin).permute(0, 3, 1, 2)
        w = c.effective(); w.backward(back(de))
        check("ws fwd", "eff", back(eff), w, 1e-3)
        d, r = back(g).flatten(1), c.weight.grad.flatten(1)
        check("ws bwd", "dw", d / r.abs().amax(1, True).clamp_min(1e-9), r / r.abs().amax(1, True).clamp_min(1e-9), 2e-4)
        check("ws bwd", "dgain", g[gi:gi + out], c.gain.grad, 1e-4)
        o += k; gi += out


def test_optim(steps=30, max_norm=0.7):
    torch.manual_seed(2); n, dec, scale = 10007, 6000, 4096.0
    a, b = torch.randn(dec, device=dev), torch.randn(n - dec, device=dev)
    p = torch.cat([a, b]); ema_ref = p.clone(); a.requires_grad_(); b.requires_grad_()
    opt = torch.optim.AdamW([dict(params=[a], weight_decay=0.05), dict(params=[b], weight_decay=0.0)], lr=1e-2)
    m, v, ema = torch.zeros_like(p), torch.zeros_like(p), p.clone()
    state = torch.zeros(len(STATE), device=dev); state[0] = scale; log = torch.zeros(LOG_CAP, len(STATE), device=dev)
    lib("head").dd_optim_scratch.restype = C.c_size_t; scr = torch.zeros(lib("head").dd_optim_scratch(n) // 4, device=dev)
    good = 0; sc = scale
    for s in range(steps):
        g = torch.randn(n, device=dev) * 10 ** (-3 + 2 * float(torch.rand(1))); lr = 1e-2 * (1 - s / steps)
        bad = s in (7, 8, 20); gs = g * sc
        if bad: gs[n // 3] = float("inf") if s == 7 else float("nan"); before = p.clone(), m.clone(), v.clone(), ema.clone()
        call("dd_optim", p, gs, m, v, ema, n, dec, state, log, LOG_CAP, scr, lr, 0.9, 0.999, 1e-8, 0.05, max_norm, 0.99, 10, 2.0 ** 20)
        if bad:
            sc = max(sc / 2, 1); good = 0
            if not all(torch.equal(x, y) for x, y in zip(before, (p, m, v, ema))): raise AssertionError("a bad step changed the parameters")
            continue
        a.grad, b.grad = g[:dec].clone(), g[dec:].clone(); nr = torch.nn.utils.clip_grad_norm_([a, b], max_norm)
        for q in opt.param_groups: q["lr"] = lr
        opt.step(); t = s + 1 - sum(k <= s for k in (7, 8, 20)); d = min(0.99, (1 + t) / (10 + t))
        ref = torch.cat([a, b]).detach(); ema_ref += (1 - d) * (ref - ema_ref); good += 1
        if good == 10: sc *= 2; good = 0
        check("optim", "norm", log[s, STATE.index("norm")], nr, 1e-5); check("optim", "p", p, ref, 3e-6); check("optim", "ema", ema, ema_ref, 3e-6)
    r = state.view(torch.int32).tolist()
    if (r[1], r[3], r[4]) != (steps - 3, 3, steps) or float(state[0]) != sc: raise AssertionError(f"counters {r[:5]} scale {float(state[0])} expected {sc}")


def main():
    for N, gh, gw, c, ctx in ((4, 34, 60, 128, True), (3, 34, 60, 128, False), (1, 30, 54, 96, True), (6, 23, 40, 128, True), (2, 1, 1, 64, True), (5, 34, 81, 64, False), (2, 9, 7, 16, True)):
        for kind in ("random", "ties", "zero", "undecided"): test_head(N, gh, gw, c, ctx, kind)
    test_head(3, 34, 60, 128, True, "random", hd=96)
    test_ws(); test_optim()
    for k, e in worst.items(): print(f"{k:16s} worst relative error {e:.2e}")
    print("test_head ok")


if __name__ == "__main__": sys.exit(main())
