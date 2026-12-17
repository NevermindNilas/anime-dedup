"""Train DedupNet on on-the-fly pair crops."""
import argparse, json, math, random, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from dedup import gpu_gate
from dedup.data import PairCrops, segment_list, encodes_of
from dedup.evaluate import score_encode, rates
from dedup.labels import T_LO, T_HI
from dedup.model import DedupNet, count_params

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--bs", type=int, default=96)
ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--crop", type=int, default=256); ap.add_argument("--width", default="16,24,48,96"); ap.add_argument("--blocks", default="1,1,1")
ap.add_argument("--cell_w", type=float, default=0.5); ap.add_argument("--eval_every", type=int, default=4000); ap.add_argument("--val_segs", type=int, default=24)
ap.add_argument("--init", default=""); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
run = Path("runs") / args.name; run.mkdir(parents=True, exist_ok=True)
json.dump(vars(args), open(run / "args.json", "w"))
torch.manual_seed(args.seed); dev = "cuda"
model = DedupNet(tuple(int(x) for x in args.width.split(",")), tuple(int(x) for x in args.blocks.split(","))).to(dev).to(memory_format=torch.channels_last)
if args.init: model.load_state_dict(torch.load(args.init, map_location="cpu")["model"])
print("params", count_params(model), flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05, anneal_strategy="cos")
scaler = torch.amp.GradScaler("cuda")
dl = DataLoader(PairCrops("train", crop=args.crop, seed=args.seed), batch_size=args.bs, num_workers=args.workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)

def balanced_bce(logit, y, valid):
    l = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    pos = valid & (y > 0.5); neg = valid & (y < 0.5)
    lp = l[pos].mean() if pos.any() else l.sum() * 0; ln = l[neg].mean() if neg.any() else l.sum() * 0
    return 0.5 * (lp + ln)

def validate():
    model.eval(); rng = random.Random(0); segs = segment_list("val"); rng.shuffle(segs); S, L = [], []
    for seg in segs[:args.val_segs]:
        encs, _ = encodes_of(seg)
        for enc, _ in rng.sample(encs, min(2, len(encs))):
            r = score_encode(seg, enc, model, max_pairs=72, start=rng.randrange(0, 600), device=dev)
            S.append(r["strength"]); L.append(r["logit"])
    model.train()
    if not S: return {}
    S, L = np.concatenate(S), np.concatenate(L)
    return rates(L > 0, S)

t0 = time.time(); step = 0; ema = {}; paused = 0.0
model.train()
for batch in dl:
    paused += gpu_gate.wait_free()
    a = batch["a"].to(dev, non_blocking=True).float().div_(255).contiguous(memory_format=torch.channels_last)
    b = batch["b"].to(dev, non_blocking=True).float().div_(255).contiguous(memory_format=torch.channels_last)
    e = batch["e"].to(dev, non_blocking=True).float()
    cs = e.flatten(1).amax(1)
    y = (cs > T_HI).float(); valid = (cs > T_HI) | (cs < T_LO)
    yc = (e > T_HI).float(); vc = (e > T_HI) | (e < T_LO)
    with torch.autocast("cuda", dtype=torch.float16):
        logit, cell = model(a, b)
    logit = logit.float(); cell = cell.float().squeeze(1)
    loss_f = balanced_bce(logit, y, valid); loss_c = balanced_bce(cell, yc, vc)
    loss = loss_f + args.cell_w * loss_c
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    scaler.step(opt); scaler.update(); sched.step(); step += 1
    with torch.no_grad():
        pred = logit > 0
        m = dict(loss=loss.item(), lf=loss_f.item(), lc=loss_c.item(),
                 keep=pred[valid & (y > .5)].float().mean().item() if (valid & (y > .5)).any() else float("nan"),
                 dup=(~pred[valid & (y < .5)]).float().mean().item() if (valid & (y < .5)).any() else float("nan"),
                 pos=(y[valid].mean().item() if valid.any() else float("nan")))
    for k, v in m.items():
        if v == v: ema[k] = v if k not in ema else 0.98 * ema[k] + 0.02 * v
    if step % 200 == 0:
        print(f"step {step} " + " ".join(f"{k}={v:.4f}" for k, v in ema.items()) + f" lr={sched.get_last_lr()[0]:.2e} {step * args.bs / (time.time() - t0):.0f} crops/s paused={paused:.0f}s", flush=True)
    if step % args.eval_every == 0 or step == args.steps:
        v = validate(); print(f"VAL step {step} {json.dumps(v)}", flush=True)
        torch.save(dict(model=model.state_dict(), args=vars(args), step=step, val=v), run / "last.pt")
    if step >= args.steps: break
print("done", time.time() - t0, flush=True)
