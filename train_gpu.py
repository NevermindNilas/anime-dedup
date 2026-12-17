"""GPU-bound training: crops live in VRAM as uint8, sampling/augmentation/labels run on the GPU.

The GPU is taken in 30 s slices through the shared lock queue (dedup.gpu_gate.Slice).
"""
import argparse, json, queue, random, threading, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from dedup.gpu_gate import Slice
from dedup.labels import T_LO, T_HI
from dedup.model import DedupNet, count_params

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--shards", default="data/cache/train"); ap.add_argument("--val", default="data/cache/val")
ap.add_argument("--iters", type=float, default=8e6, help="total training samples"); ap.add_argument("--bs", type=int, default=512)
ap.add_argument("--lr", type=float, default=4e-3); ap.add_argument("--wd", type=float, default=1e-2)
ap.add_argument("--pool", type=int, default=5, help="shards resident in VRAM"); ap.add_argument("--refresh", type=int, default=2, help="shards swapped per slice")
ap.add_argument("--width", default="16,24,48,96"); ap.add_argument("--blocks", default="1,1,1"); ap.add_argument("--cell_w", type=float, default=0.5)
ap.add_argument("--crop", type=int, default=224); ap.add_argument("--compile", type=int, default=0); ap.add_argument("--init", default="")
ap.add_argument("--evals", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
run = Path("runs") / args.name; run.mkdir(parents=True, exist_ok=True); json.dump(vars(args), open(run / "args.json", "w"))
torch.manual_seed(args.seed); random.seed(args.seed); dev = "cuda"
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

# ---- shard reader thread: disk -> host RAM; uploads happen in the main thread inside our slice -----
shards = sorted(Path(args.shards).glob("e_*.npy")); assert shards, "no shards"
print(f"{len(shards)} shards", flush=True)
q = queue.Queue(maxsize=2)
def reader():
    rng = random.Random(args.seed)
    while True:
        order = shards[:]; rng.shuffle(order)
        for e in order:
            a = torch.from_numpy(np.load(str(e).replace("e_", "a_"))); b = torch.from_numpy(np.load(str(e).replace("e_", "b_")))
            q.put((a, b, torch.from_numpy(np.load(e))))
threading.Thread(target=reader, daemon=True).start()

sl = Slice(); sl.acquire()
model = DedupNet(tuple(int(x) for x in args.width.split(",")), tuple(int(x) for x in args.blocks.split(","))).to(dev).to(memory_format=torch.channels_last)
if args.init: model.load_state_dict(torch.load(args.init, map_location="cpu")["model"])
print("params", count_params(model), flush=True)
fwd = torch.compile(model) if args.compile else model
steps = int(args.iters / args.bs)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, fused=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.04, anneal_strategy="cos")
scaler = torch.amp.GradScaler("cuda")

pool = []
def upload(n):
    for _ in range(n):
        try: a, b, e = q.get(timeout=120 if not pool else 0.01)
        except queue.Empty: return
        item = (a.to(dev), b.to(dev), e.to(dev).float())
        if len(pool) < args.pool: pool.append(item)
        else: pool[random.randrange(len(pool))] = item
upload(args.pool)

def sample(bs):
    k = random.randrange(len(pool)); a, b, e = pool[k]
    idx = torch.randint(0, a.shape[0], (bs,), device=dev)
    C = args.crop; full = a.shape[-1]; m = (full - C) // 16
    oy, ox = random.randint(0, m) * 16, random.randint(0, m) * 16
    a = a[idx, :, oy:oy + C, ox:ox + C]; b = b[idx, :, oy:oy + C, ox:ox + C]; e = e[idx, oy // 16:(oy + C) // 16, ox // 16:(ox + C) // 16]
    if random.random() < 0.5: a, b, e = a.flip(-1), b.flip(-1), e.flip(-1)
    if random.random() < 0.3: a, b, e = a.flip(-2), b.flip(-2), e.flip(-2)
    sw = torch.rand(bs, 1, 1, 1, device=dev) < 0.5
    a, b = torch.where(sw, b, a), torch.where(sw, a, b)
    a = a.contiguous(memory_format=torch.channels_last).float().div_(255); b = b.contiguous(memory_format=torch.channels_last).float().div_(255)
    return a, b, e

def bal_bce(logit, y, valid):
    l = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    pos = (valid & (y > 0.5)).float(); neg = (valid & (y < 0.5)).float()
    return 0.5 * ((l * pos).sum() / pos.sum().clamp_min(1) + (l * neg).sum() / neg.sum().clamp_min(1))

# ---- validation on full frames ---------------------------------------------------------------------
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
    # threshold-free view: best balanced point
    order = np.sort(L[chg | dup]); best = max(((min((L[chg] > t).mean(), (L[dup] <= t).mean()), t) for t in order[::max(1, len(order) // 400)]), default=(0, 0))
    out["best_min"], out["best_t"] = float(best[0]), float(best[1])
    return out

ring = torch.zeros(args.crop // 16, args.crop // 16, dtype=torch.bool, device=dev); ring[1:-1, 1:-1] = True
model.train(); t0 = time.time(); busy = 0.0; ema = {}; eval_at = {int(steps * (i + 1) / args.evals) for i in range(args.evals)}
tb = time.time()
for step in range(1, steps + 1):
    if sl.expired():
        busy += time.time() - tb; sl.release(); sl.acquire(); upload(args.refresh); tb = time.time()
    a, b, e = sample(args.bs)
    # label cells are dilated by 8 px, so the outer ring can be marked by a change just outside the crop:
    # the crop label uses interior cells for "changed", all cells for "duplicate"; the ring is not supervised.
    cs = e.flatten(1).amax(1); ci = e[:, 1:-1, 1:-1].flatten(1).amax(1)
    y = (ci > T_HI).float(); valid = (ci > T_HI) | (cs < T_LO)
    yc = (e > T_HI).float(); vc = ((e > T_HI) | (e < T_LO)) & ring
    with torch.autocast("cuda", dtype=torch.float16):
        logit, cell = fwd(a, b)
    logit = logit.float(); cell = cell.float().squeeze(1)
    loss_f = bal_bce(logit, y, valid); loss_c = bal_bce(cell, yc, vc); loss = loss_f + args.cell_w * loss_c
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    scaler.step(opt); scaler.update(); sched.step()
    if step % 100 == 0:
        with torch.no_grad():
            pred = logit > 0; p = valid & (y > .5); n = valid & (y < .5)
            m = dict(loss=loss.item(), lf=loss_f.item(), lc=loss_c.item(), keep=pred[p].float().mean().item(), dup=(~pred[n]).float().mean().item())
        for k, v in m.items():
            if v == v: ema[k] = v if k not in ema else 0.9 * ema[k] + 0.1 * v
    if step % 1000 == 0:
        el = busy + time.time() - tb
        print(f"step {step}/{steps} " + " ".join(f"{k}={v:.4f}" for k, v in ema.items()) + f" lr={sched.get_last_lr()[0]:.1e} gpu_time={el:.0f}s {step * args.bs / el:.0f} samples/s wall={time.time() - t0:.0f}s lockwait={sl.waited:.0f}s", flush=True)
    if step in eval_at:
        v = validate(); print(f"VAL step {step} {json.dumps(v)}", flush=True)
        torch.save(dict(model=model.state_dict(), args=vars(args), step=step, val=v), run / "last.pt")
sl.release()
print("done wall", time.time() - t0, flush=True)
