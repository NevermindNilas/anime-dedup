"""Training engine of DedupNet v3: whole steps out of the kernels in cuda/ (conv, wgrad, head).

The engine owns flat parameter buffers and one activation arena. A step is a fixed list of kernel calls whose arguments are
bound once per frame size, so the host does the same small amount of work for every batch size and never waits for the GPU.
Loss scale, step counter, clipping and metrics live in device memory; `metrics()` returns what has arrived so far.

    eng = TrainEngine(DedupNetV3(), batch=64, sizes=[(540, 960), (480, 854)])
    eng.step(pool, desc, labels, lr)          # pool uint8 [cap][H][W][4], desc int32 [batch][8], labels fp16 [lcap][gh][gw]
    logits, y = eng.evaluate(pool, desc, labels)     # EMA weights by default
"""
from __future__ import annotations

import ctypes as C
import math
from pathlib import Path

import torch

LIB = Path(__file__).resolve().parents[1] / "cuda" / "lib"
P, I, F = C.c_void_p, C.c_int, C.c_float
SIG = {  # argument types without the trailing stream; entry point -> (library, types)
    "dd_conv_fwd": ("conv", [P, P, P, P, P] + [I] * 7),
    "dd_conv_bwd": ("conv", [P, P, P, P, P] + [I] * 6),
    "dd_conv_wgrad": ("wgrad", [P, P, P, P] + [I] * 6 + [P]),
    "dd_stem_fwd": ("wgrad", [P, P, P, P, P] + [I] * 4),
    "dd_stem_wgrad": ("wgrad", [P, P, P, P, P] + [I] * 4 + [P]),
    "dd_head_step": ("head", [P, P, P, P, P, P, P, P, P, P, P] + [I] * 5 + [F, I, I]),
    "dd_ws_fwd": ("head", [P, P, P, I]),
    "dd_ws_bwd": ("head", [P, P, P, P, I]),
    "dd_optim": ("head", [P] * 5 + [I, I, P, P, I, P] + [F] * 7 + [I, F]),
}
STATE = ["scale", "t", "good", "skipped", "steps", "norm", "mult", "bc1", "bc2", "ema_d", "bad", "loss", "loss_f", "loss_c",
         "n_pos", "n_neg", "c_pos", "c_neg", "keep", "dup"]                   # struct State in cuda/head.cu
STATE_INT = {"t", "good", "skipped", "steps", "bad"}
LOG_CAP = 1024
CONV_PARTS = ("conv", "wgrad")
_libs: dict = {}


def lib(name):
    if name not in _libs:
        _libs[name] = C.CDLL(str(LIB / f"libdd_{name}.so"))
    return _libs[name]


def have(name, symbol=None):
    return (LIB / f"libdd_{name}.so").exists() and (symbol is None or hasattr(lib(name), symbol))


class Slot:
    """A tensor argument that changes from step to step (pool, descriptors, labels)."""

    def __init__(self):
        self.c, self.t = P(), None

    def set(self, t):
        self.t = t
        self.c.value = None if t is None else t.data_ptr()


def _ptr(x):
    if x is None: return None
    return x.c if isinstance(x, Slot) else P(x.data_ptr()) if isinstance(x, torch.Tensor) else x


class TrainEngine:
    def __init__(self, model, batch, sizes, *, cell_w=0.5, betas=(0.9, 0.999), eps=1e-8, wd=1e-2, max_norm=5.0, ema=0.999,
                 loss_scale=65536.0, max_scale=2.0 ** 24, growth=2000, device="cuda", standins=None):
        """batch: largest batch size, sizes: list of (H, W) that step/evaluate will see. standins: module with PyTorch versions of the
        conv/wgrad entry points taking tensors instead of pointers (tests/standins.py), used for the libraries that are missing."""
        self.dev, self.batch, self.sizes = torch.device(device), int(batch), [tuple(s) for s in sizes]
        self.width, self.blocks, self.has_ctx = model.width, model.blocks, model.ctx is not None
        self.head = model.fc1.out_features
        self.hyper = dict(cell_w=cell_w, b1=betas[0], b2=betas[1], eps=eps, wd=wd, max_norm=max_norm, ema=ema, max_scale=max_scale, growth=growth)
        if model.diff_gain != 8.0: raise ValueError("the stem kernels use diff_gain 8")
        self.standins = standins
        self.stream = P(torch.cuda.current_stream(self.dev).cuda_stream)
        w0, w1, w2, w3 = self.width
        # (module name, inputs, outputs, stride); a residual block is a pair of layers "<stage>.<i>.a" / ".b"
        self.convs = [("c1", 9, w0, 2), ("c2", w0, w1, 2)]
        for stage, down, cin, c, n in (("s4", None, w1, w1, self.blocks[0]), ("s8", "d8", w1, w2, self.blocks[1]), ("s16", "d16", w2, w3, self.blocks[2])):
            if down: self.convs.append((down, cin, c, 2))
            for i in range(n): self.convs += [(f"{stage}.{i}.a", c, c, 1), (f"{stage}.{i}.b", c, c, 1)]
        # flat layout: weights that decay first (convolutions, then head matrices), then gains and biases; every tensor starts on 64 values
        shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        order = [f"{c[0]}.weight" for c in self.convs]
        order += [k for k in shapes if k not in order and len(shapes[k]) > 1]
        order += [k for k in shapes if len(shapes[k]) == 1]
        self.off, self.shape, o = {}, shapes, 0
        for k in order:
            n = math.prod(shapes[k]); self.off[k] = (o, n); o += -(-n // 64) * 64
        self.n, self.n_decay = o, min(self.off[k][0] for k in shapes if len(shapes[k]) == 1)
        last = f"{self.convs[-1][0]}.weight"
        self.n_conv = -(-sum(self.off[last]) // 64) * 64
        z = lambda n, dt=torch.float32: torch.zeros(n, dtype=dt, device=self.dev)
        self.p, self.g, self.m, self.v, self.ema = (z(self.n) for _ in range(5))
        self.eff, self.deff = z(self.n_conv, torch.float16), z(self.n_conv)
        rows = [[self.off[f"{k}.weight"][0] + r * 9 * cin, 9 * cin, self.off[f"{k}.gain"][0] + r, 0] for k, cin, c, _ in self.convs for r in range(c)]
        self.rows = torch.tensor(rows, dtype=torch.int32, device=self.dev)
        self.state = z(len(STATE)); self.state_eval = z(len(STATE)); self.log = z((LOG_CAP, len(STATE)))
        self.state[0] = loss_scale
        self.logits, self.y = z(self.batch), z(self.batch)
        head = lib("head")
        head.dd_optim_scratch.restype = C.c_size_t; head.dd_head_scratch.restype = C.c_size_t
        acts, grids = 0, 0
        for H, W in self.sizes:
            a, big = self._activations(H, W, self.batch)
            acts = max(acts, sum(n for _, _, n in a)); grids = max(grids, -(-H // 16) * -(-W // 16))
        self.arena = z(acts, torch.float16)
        h4 = max(-(-H // 4) * -(-W // 4) for H, W in self.sizes) * w1; h2 = max(-(-H // 2) * -(-W // 2) for H, W in self.sizes) * w0
        h8 = max(-(-H // 8) * -(-W // 8) for H, W in self.sizes) * w2; h16 = grids * w3
        self.garena = [z(self.batch * max(h4, h8, h16), torch.float16) for _ in range(3)]
        self.gstem = z(self.batch * h2, torch.float16)
        self.cells = z(self.batch * grids)
        sc = max(max(head.dd_head_scratch(self.batch, -(-H // 16), -(-W // 16), w3, self.head) for H, W in self.sizes), head.dd_optim_scratch(self.n), self._wgrad_scratch())
        self.scratch = z((sc + 3) // 4)
        self.pool, self.desc, self.labels, self.lr = Slot(), Slot(), Slot(), F(0.0)
        self.plans, self._keep = {}, []
        self._host = torch.empty((LOG_CAP, len(STATE)), pin_memory=True); self._ev = None; self._seen = 0; self.steps = 0
        self.load(model.state_dict()); self._check_kernels()

    def _check_kernels(self):
        """The kernels exist for a list of channel counts and only print a message for others: make sure ours are among them."""
        for cin, c, s in sorted({q[1:] for q in self.convs[1:]}):
            nan = lambda *n: torch.full(n, float("nan"), device=self.dev)
            x, g, w = (torch.zeros(n, dtype=torch.float16, device=self.dev) for n in ((1, 32, 32, cin), (1, 32 // s, 32 // s, c), (c * 9 * cin,)))
            y, dx, dw, db, plan = nan(*g.shape).half(), nan(*x.shape).half(), nan(c * 9 * cin), nan(c), []
            self._bind(plan, "", "dd_conv_fwd", x, y, w, torch.zeros(c, device=self.dev), None, 1, 1, 32, 32, cin, c, s)
            self._bind(plan, "", "dd_conv_bwd", g, dx, w, x, None, 1, 32, 32, cin, c, s)
            self._bind(plan, "", "dd_conv_wgrad", x, g, dw, db, 1, 32, 32, cin, c, s, self.scratch)
            for (_, fn, a), out in zip(plan, (y, dx, dw)):
                fn(*a)
                if bool(out.isnan().any()): raise ValueError(f"no working kernel for {cin} -> {c} channels, stride {s} ({fn.__name__})")

    # ---- buffers ---------------------------------------------------------------------------------------
    @staticmethod
    def _int(t):
        return t.view(torch.int32)

    def _activations(self, H, W, N):
        """[(layer, (h, w, c), values)] in execution order: the output of every convolution."""
        out, h, w = [], H, W
        for k, _, c, s in self.convs:
            h, w = -(-h // s), -(-w // s)
            out.append((k, (h, w, c), N * h * w * c))
        return out, max(o[2] for o in out)

    def _wgrad_scratch(self):
        if not have("wgrad"): return 0
        f = getattr(lib("wgrad"), "dd_wgrad_scratch", None)
        if f is None: return 0
        f.restype = C.c_size_t; f.argtypes = [I] * 6; n = 0
        for H, W in self.sizes:
            h, w = H, W
            for _, cin, c, s in self.convs:
                n = max(n, f(self.batch, h, w, cin, c, s))
                h, w = -(-h // s), -(-w // s)
        return n

    def _t(self, flat, name):
        o, n = self.off[name]
        return flat[o:o + n]

    # ---- kernel calls ----------------------------------------------------------------------------------
    def _bind(self, plan, tag, name, *args):
        part, types = SIG[name]
        if part in CONV_PARTS and self.standins is not None and (not have(part, name) or name in getattr(self.standins, "FORCE", ())):
            plan.append((tag, getattr(self.standins, name), args)); return
        fn = getattr(lib(part), name)
        fn.restype = None; fn.argtypes = types + [P]
        plan.append((tag, fn, tuple(a if isinstance(a, (int, float, C._SimpleCData, C.Array)) else _ptr(a) for a in args) + (self.stream,)))

    def _head_ptrs(self, flat):
        names = ["ctx.weight", "ctx.bias", "cell.weight", "cell.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
        a = (P * 8)(*[self._t(flat, k).data_ptr() if k in self.off else None for k in names])
        self._keep.append(a)
        return C.cast(a, P)

    def _plan(self, H, W, N, train, labeled=True, src="p"):
        key = (H, W, N, train, labeled, src)
        if key in self.plans: return self.plans[key]
        if (H, W) not in self.sizes or N > self.batch: raise ValueError(f"{H}x{W} batch {N} was not declared when the engine was built")
        flat = getattr(self, src); plan = []; bind = lambda *a: self._bind(plan, *a)
        acts, o = {}, 0
        for k, (h, w, c), n in self._activations(H, W, N)[0]:
            acts[k] = (self.arena[o:o + n].view(N, h, w, c), h, w); o += n
        eff = lambda k: self._t(self.eff, f"{k}.weight"); bias = lambda k: self._t(flat, f"{k}.bias")
        bind("ws_fwd", "dd_ws_fwd", flat, self.eff, self.rows, len(self.rows))
        inp = {}                                            # layer -> (input activation, its size, residual input)
        x = None
        for k, cin, c, s in self.convs:
            y, h, w = acts[k]
            if x is None:
                bind("c1 fwd", "dd_stem_fwd", self.pool, self.desc, y, eff(k), bias(k), N, H, W, c); inp[k] = (None, H, W)
            else:
                xt, xh, xw = x
                res = inp[k[:-1] + "a"][0] if k.endswith(".b") else None
                bind(f"{k} fwd", "dd_conv_fwd", xt, y, eff(k), bias(k), res, 1, N, xh, xw, cin, c, s); inp[k] = (xt, xh, xw)
            x = (y, h, w)
        f, gh, gw = x
        gbuf = lambda i, like: self.garena[i % 3][:like.numel()].view(like.shape)
        g, gi = gbuf(0, f), 0
        bind("head", "dd_head_step", f, g if train else None, self._head_ptrs(flat), self._head_ptrs(self.g), self.labels if labeled else None, self.desc,
             self.logits, self.y, self.cells, self.state if train else self.state_eval, self.scratch, N, gh, gw, self.width[3], self.head, self.hyper["cell_w"], 1, int(train))
        if train:
            carry = None                                    # gradient at a block's output, also the gradient of its residual path
            for k, cin, c, s in reversed(self.convs):
                xt, xh, xw = inp[k]
                dw, db = self._t(self.deff, f"{k}.weight"), self._t(self.g, f"{k}.bias")
                if xt is None:
                    bind("c1 wgrad", "dd_stem_wgrad", self.pool, self.desc, g, dw, db, N, H, W, c, self.scratch); continue
                bind(f"{k} wgrad", "dd_conv_wgrad", xt, g, dw, db, N, xh, xw, cin, c, s, self.scratch)
                if k.endswith(".b"): carry = g
                gi += 1
                dx = self.gstem[:xt.numel()].view(xt.shape) if k == "c2" else gbuf(gi, xt)
                bind(f"{k} bwd", "dd_conv_bwd", g, dx, eff(k), xt, carry if k.endswith(".a") else None, N, xh, xw, cin, c, s)
                g = dx
            bind("ws_bwd", "dd_ws_bwd", self.p, self.deff, self.g, self.rows, len(self.rows))
            q = self.hyper
            opt = []
            self._bind(opt, "optim", "dd_optim", self.p, self.g, self.m, self.v, self.ema, self.n, self.n_decay, self.state, self.log, LOG_CAP, self.scratch,
                       self.lr, q["b1"], q["b2"], q["eps"], q["wd"], q["max_norm"], q["ema"], q["growth"], q["max_scale"])
            self.plans[key] = (plan, opt)
        else:
            self.plans[key] = (plan, [])
        return self.plans[key]

    def _args(self, pool, desc, labels):
        H, W = pool.shape[1:3]                              # the kernels get bare pointers: a wrong tensor would be read as garbage
        if not (pool.is_cuda and pool.dtype == torch.uint8 and pool.shape[3] == 4 and pool.is_contiguous()): raise ValueError("pool must be a contiguous uint8 [cap][H][W][4] tensor on the GPU")
        if not (desc.is_cuda and desc.dtype == torch.int32 and desc.shape[1] == 8 and desc.is_contiguous()): raise ValueError("desc must be a contiguous int32 [N][8] tensor on the GPU")
        if labels is not None and not (labels.is_cuda and labels.dtype == torch.float16 and labels.shape[1:] == (-(-H // 16), -(-W // 16)) and labels.is_contiguous()):
            raise ValueError("labels must be a contiguous float16 [cap][ceil(H/16)][ceil(W/16)] tensor on the GPU")
        self.pool.set(pool); self.desc.set(desc); self.labels.set(labels)
        return H, W, desc.shape[0]

    # ---- training --------------------------------------------------------------------------------------
    def step(self, pool, desc, labels, lr):
        """Enqueue one training step on the engine's stream; returns at once. The tensors must stay alive and unchanged until the GPU is done."""
        plan, opt = self._plan(*self._args(pool, desc, labels), True)
        self.lr.value = lr
        for _, fn, a in plan: fn(*a)
        for _, fn, a in opt: fn(*a)
        self.steps += 1

    def backward(self, pool, desc, labels):
        """Forward and backward without the optimizer: fills self.g (times the loss scale). For tests and profiling."""
        for _, fn, a in self._plan(*self._args(pool, desc, labels), True)[0]: fn(*a)

    def grads(self):
        """Unscaled parameter gradients in PyTorch layout (waits for the GPU)."""
        return self._export(self.g / self.state[0])

    def profile(self, pool, desc, labels, lr=0.0, reps=9):
        """Time per kernel call: {tag: (ms, multiply-accumulates in 1e9, activation bytes read and written in 1e6)}. The fastest of reps, so that other
        users of the GPU disturb it little. Waits for the GPU; runs whole training steps."""
        plan, opt = self._plan(*self._args(pool, desc, labels), True); self.lr.value = lr
        calls = plan + opt; t = []
        for _ in range(reps):
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(len(calls) + 1)]; ev[0].record()
            for (_, fn, a), e in zip(calls, ev[1:]): fn(*a); e.record()
            torch.cuda.synchronize(self.dev); self.steps += 1
            t.append([ev[i].elapsed_time(ev[i + 1]) for i in range(len(calls))])
        best = torch.tensor(t).amin(0).tolist()
        H, W, N = self._args(pool, desc, labels); work = {}; hi, wi = H, W
        for k, (h, w, c), n in self._activations(H, W, N)[0]:
            cin, s = next((q[1], q[3]) for q in self.convs if q[0] == k); xb = N * (2 * 4 * H * W if k == "c1" else 2 * hi * wi * cin) / 1e6; yb = 2 * n / 1e6
            res = xb if k.endswith((".a", ".b")) else 0
            work[f"{k} fwd"] = (n * 9 * cin / 1e9, xb + yb + (res if k.endswith(".b") else 0)); work[f"{k} wgrad"] = (n * 9 * cin / 1e9, xb + yb)
            work[f"{k} bwd"] = (n * 9 * cin / 1e9, 2 * xb + yb + (res if k.endswith(".a") else 0)); hi, wi = h, w
        return {c[0]: (ms, *work.get(c[0], (0.0, 0.0))) for c, ms in zip(calls, best)}

    @torch.no_grad()
    def evaluate(self, pool, desc, labels=None, ema=True):
        """Forward pass for up to `batch` samples. Returns (logits, y) as views of device tensors that the next call overwrites;
        y: 1 changed, 0 duplicate, -1 undecided or no labels. Cell logits: self.cells; losses of the batch: self.state_eval (layout STATE)."""
        H, W, n = self._args(pool, desc, labels)
        for _, fn, a in self._plan(H, W, n, False, labels is not None, "ema" if ema else "p")[0]: fn(*a)
        return self.logits[:n], self.y[:n]

    # ---- metrics ---------------------------------------------------------------------------------------
    def metrics(self, wait=False):
        """Steps finished since the last call that have reached the host, as dicts; without wait never blocks (a copy started by one call
        is delivered by a later one). keep / dup: share of changed / duplicate pairs decided correctly, NaN without such pairs."""
        out = []
        if self._ev is not None and (wait or self._ev[0].query()):
            self._ev[0].synchronize(); out = self._collect(self._ev[1]); self._ev = None
        if self._ev is None and self.steps > self._seen:
            self._host.copy_(self.log, non_blocking=True)
            e = torch.cuda.Event(); e.record(); self._ev = (e, self.steps)
            if wait: out += self.metrics(True)
        return out

    def _collect(self, upto):
        out = []
        for s in range(max(self._seen, upto - LOG_CAP), upto):
            r = self._host[s % LOG_CAP]; i = self._int(r).tolist(); r = r.tolist()
            out.append({k: i[j] if k in STATE_INT else r[j] for j, k in enumerate(STATE)} | {"step": s + 1})
        self._seen = upto
        return out

    # ---- weights and state -----------------------------------------------------------------------------
    def _export(self, flat):
        out = {}
        for k, s in self.shape.items():
            t = self._t(flat, k)
            conv = len(s) == 4 and s[2] == 3
            out[k] = (t.view(s[0], 3, 3, s[1]).permute(0, 3, 1, 2) if conv else t.view(s)).contiguous().clone()
        return out

    def _import(self, flat, sd):
        for k, s in self.shape.items():
            t = sd[k].detach().to(self.dev, torch.float32)
            if tuple(t.shape) != s: raise ValueError(f"{k}: {tuple(t.shape)} instead of {s}")
            self._t(flat, k).copy_((t.permute(0, 2, 3, 1) if len(s) == 4 and s[2] == 3 else t).reshape(-1))

    def load(self, sd, ema=None):
        """Load a DedupNetV3 state dict (and its EMA, by default the same weights); keeps the optimizer state."""
        self._import(self.p, sd); self._import(self.ema, sd if ema is None else ema)

    def state_dict(self, ema=False):
        """Weights as a DedupNetV3 state dict on the CPU."""
        return {k: v.cpu() for k, v in self._export(self.ema if ema else self.p).items()}

    def save_state(self):
        """Everything needed to continue training exactly."""
        return dict(model=self.state_dict(), ema=self.state_dict(True), m={k: v.cpu() for k, v in self._export(self.m).items()},
                    v={k: v.cpu() for k, v in self._export(self.v).items()}, state=self.state.cpu(), steps=self.steps)

    def load_state(self, s):
        self.load(s["model"], s["ema"]); self._import(self.m, s["m"]); self._import(self.v, s["v"])
        self.state.copy_(s["state"].to(self.dev)); self.steps = self._seen = s["steps"]; self._ev = None
