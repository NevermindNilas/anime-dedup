"""GPU-bound training on full frames.

CPU workers decode frame pairs continuously; the pairs live in VRAM ring buffers (one per frame size) and every
step samples, augments and labels its batch on the GPU, so the GPU never waits for the CPU.
The GPU is taken in 30 s slices through the shared lock queue (dedup.gpu_gate.Slice).
"""
import argparse, json, queue, random, threading, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from dedup.data import PairFrames
from dedup.gpu_gate import Slice
from dedup.labels import T_LO, T_HI
from dedup.model import DedupNet, count_params

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--val", default="data/cache/val")
ap.add_argument("--iters", type=float, default=1.5e6, help="total training frame pairs"); ap.add_argument("--bs", type=int, default=48)
ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--wd", type=float, default=1e-2)
ap.add_argument("--pool_gb", type=float, default=9.0); ap.add_argument("--min_fill", type=int, default=600); ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--width", default="16,32,64,128"); ap.add_argument("--blocks", default="1,2,2"); ap.add_argument("--cell_w", type=float, default=0.5)
ap.add_argument("--recal", type=int, default=800, help="batches for the final BatchNorm recalibration"); ap.add_argument("--recal_fill", type=int, default=3000)
ap.add_argument("--p_far", type=float, default=0.25); ap.add_argument("--far_depth", type=int, default=4)
ap.add_argument("--init", default=""); ap.add_argument("--evals", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
run = Path("runs") / args.name; run.mkdir(parents=True, exist_ok=True); json.dump(vars(args), open(run / "args.json", "w"))
torch.manual_seed(args.seed); random.seed(args.seed); dev = "cuda"
torch.backends.cudnn.benchmark = True

# ---- CPU side: decode workers -> inbox --------------------------------------------------------------
inbox = queue.Queue(maxsize=384)
def feeder():
    dl = DataLoader(PairFrames("train", seed=args.seed, p_far=args.p_far, far_depth=args.far_depth), batch_size=None, num_workers=args.workers, prefetch_factor=8, persistent_workers=True)
    for s in dl: inbox.put(s)
threading.Thread(target=feeder, daemon=True).start()

# ---- GPU pools: one ring buffer per frame size ------------------------------------------------------
class Pool:
    def __init__(self, shape, cap):
        H, W = shape
        self.a = torch.empty((cap, 3, H, W), dtype=torch.uint8, device=dev); self.b = torch.empty_like(self.a)
        self.e = torch.empty((cap, -(-H // 16), -(-W // 16)), dtype=torch.float16, device=dev)
        self.cap, self.n, self.w = cap, 0, 0
    def add(self, s):
        i = self.w if self.n == self.cap else self.n
        self.a[i] = s["a"].to(dev); self.b[i] = s["b"].to(dev); self.e[i] = s["e"].to(dev)
        if self.n < self.cap: self.n += 1
        else: self.w = (self.w + 1) % self.cap
pools = {}; received = 0
MAIN = (540, 960); BYTES = args.pool_gb * 2 ** 30
def cap_for(shape):
    per = shape[0] * shape[1] * 6
    share = 0.72 if shape == MAIN else 0.12 if shape in ((480, 854), (360, 640)) else 0.02
    return max(64, int(BYTES * share / per))
def drain(limit=100000):
    global received
    k = 0
    while k < limit:
        try: s = inbox.get_nowait()
        except queue.Empty: break
        shape = tuple(s["a"].shape[-2:])
        if shape not in pools: pools[shape] = Pool(shape, cap_for(shape))
        pools[shape].add(s); k += 1
    received += k
    return k

def sample(bs):
    shapes = [k for k, p in pools.items() if p.n >= 16]; w = [pools[k].n for k in shapes]
    p = pools[random.choices(shapes, w)[0]]
    idx = torch.randint(0, p.n, (bs,), device=dev)
    a, b, e = p.a[idx], p.b[idx], p.e[idx].float()
    if random.random() < 0.5: a, b, e = a.flip(-1), b.flip(-1), e.flip(-1)
    if random.random() < 0.2: a, b, e = a.flip(-2), b.flip(-2), e.flip(-2)
    sw = torch.rand(bs, 1, 1, 1, device=dev) < 0.5
    a, b = torch.where(sw, b, a), torch.where(sw, a, b)
    a = a.contiguous(memory_format=torch.channels_last).float().div_(255); b = b.contiguous(memory_format=torch.channels_last).float().div_(255)
    return a, b, e

def bal_bce(logit, y, valid):
    l = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    pos = (valid & (y > 0.5)).float(); neg = (valid & (y < 0.5)).float()
    return 0.5 * ((l * pos).sum() / pos.sum().clamp_min(1) + (l * neg).sum() / neg.sum().clamp_min(1))

model = DedupNet(tuple(int(x) for x in args.width.split(",")), tuple(int(x) for x in args.blocks.split(",")))
if args.init: model.load_state_dict(torch.load(args.init, map_location="cpu")["model"])
print("params", count_params(model), flush=True)

val = []
for f in sorted(Path(args.val).glob("s_*.npy")):
    key = f.stem[2:]; val.append((np.load(f.with_name(f"a_{key}.npy"), mmap_mode="r"), np.load(f.with_name(f"b_{key}.npy"), mmap_mode="r"), np.load(f)))
@torch.no_grad()
def validate():
    model.eval(); L, S = [], []
    for a, b, s in val:
        for i in range(0, len(s), 32):
            x = torch.from_numpy(np.ascontiguousarray(a[i:i + 32])).to(dev).float().div_(255).contiguous(memory_format=torch.channels_last)
            y = torch.from_numpy(np.ascontiguousarray(b[i:i + 32])).to(dev).float().div_(255).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16): lg, _ = model(x, y)
            L.append(lg.float().cpu().numpy())
        S.append(s)
    model.train()
    if not L: return {}
    L, S = np.concatenate(L), np.concatenate(S); chg, dup = S > T_HI, S < T_LO
    out = dict(keep=float((L[chg] > 0).mean()), dup=float((L[dup] <= 0).mean()), n_chg=int(chg.sum()), n_dup=int(dup.sum()))
    order = np.sort(L[chg | dup]); best = max(((min((L[chg] > t).mean(), (L[dup] <= t).mean()), t) for t in order[::max(1, len(order) // 400)]), default=(0, 0))
    out["best_min"], out["best_t"] = float(best[0]), float(best[1])
    return out

# wait for the first frames before asking for the GPU
t0 = time.time(); host = []
while len(host) < args.min_fill:
    host.append(inbox.get())
print(f"first {len(host)} pairs decoded in {time.time() - t0:.0f}s", flush=True)
sl = Slice(); sl.acquire()
model = model.to(dev).to(memory_format=torch.channels_last)
for s in host:
    shape = tuple(s["a"].shape[-2:])
    if shape not in pools: pools[shape] = Pool(shape, cap_for(shape))
    pools[shape].add(s)
received = len(host); del host
steps = int(args.iters / args.bs)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, fused=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 2), pct_start=0.05, anneal_strategy="cos")
scaler = torch.amp.GradScaler("cuda")
model.train(); busy = 0.0; ema = {}; eval_at = {int(steps * (i + 1) / args.evals) for i in range(args.evals)}; tb = time.time()
for step in range(1, steps + 1):
    if sl.expired():
        busy += time.time() - tb; sl.release(); sl.acquire(); tb = time.time()
    if step % 20 == 0: drain(64)
    a, b, e = sample(args.bs)
    cs = e.flatten(1).amax(1); y = (cs > T_HI).float(); valid = (cs > T_HI) | (cs < T_LO)
    yc = (e > T_HI).float(); vc = (e > T_HI) | (e < T_LO)
    with torch.autocast("cuda", dtype=torch.float16):
        logit, cell = model(a, b)
    logit = logit.float(); cell = cell.float().squeeze(1)
    loss_f = bal_bce(logit, y, valid); loss_c = bal_bce(cell, yc, vc); loss = loss_f + args.cell_w * loss_c
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    scaler.step(opt); scaler.update(); sched.step()
    if step % 50 == 0:
        with torch.no_grad():
            pred = logit > 0; p = valid & (y > .5); n = valid & (y < .5)
            m = dict(loss=loss.item(), lf=loss_f.item(), lc=loss_c.item(), keep=pred[p].float().mean().item(), dup=(~pred[n]).float().mean().item())
        for k, v in m.items():
            if v == v: ema[k] = v if k not in ema else 0.9 * ema[k] + 0.1 * v
    if step % 500 == 0:
        el = busy + time.time() - tb
        print(f"step {step}/{steps} " + " ".join(f"{k}={v:.4f}" for k, v in ema.items()) + f" lr={sched.get_last_lr()[0]:.1e} gpu_time={el:.0f}s {step * args.bs / el:.0f} pairs/s fresh={received} pool={sum(p.n for p in pools.values())} wall={time.time() - t0:.0f}s lockwait={sl.waited:.0f}s", flush=True)
    if step in eval_at:
        v = validate(); print(f"VAL step {step} {json.dumps(v)}", flush=True)
        torch.save(dict(model=model.state_dict(), args=vars(args), step=step, val=v), run / "last.pt")
# ---- final BatchNorm recalibration ---------------------------------------------------------------------
# Each batch holds frames of a single size, so the running statistics left by training follow the last few
# batches. Recompute them as a plain average over many batches drawn from all pools.
@torch.no_grad()
def recalibrate_bn(n):
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in bns: m.reset_running_stats(); m.momentum = None
    model.train()
    for i in range(n):
        if sl.expired(): sl.release(); sl.acquire()
        if i % 20 == 0: drain(64)
        a, b, _ = sample(args.bs)
        with torch.autocast("cuda", dtype=torch.float16): model(a, b)
    for m in bns: m.momentum = 0.1
if args.recal:
    while sum(p.n for p in pools.values()) < args.recal_fill:
        sl.release()
        while inbox.qsize() < 128: time.sleep(0.5)
        sl.acquire(); drain(256)
    recalibrate_bn(args.recal)
    v = validate(); print(f"VAL recalibrated {json.dumps(v)}", flush=True)
    torch.save(dict(model=model.state_dict(), args=vars(args), step=steps, val=v), run / "final.pt")
sl.release()
print("done wall", time.time() - t0, flush=True)
