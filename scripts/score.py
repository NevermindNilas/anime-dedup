"""Score consecutive frame pairs of benchmark encodes with a model and/or the baselines.

usage: score.py --split test --tag NAME [--model ckpt.pt] [--baselines] [--window 120] [--encodes a,b,c | --per_tier 2]
Decoding runs on CPU threads without the GPU; the GPU is taken in slices only when a few windows are ready.
output: data/scores/<tag>/<vid>.<seg>.<enc>.npz with n, strength, logit and baseline scores.
"""
import argparse, json, queue, random, sys, threading, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.baselines import BASELINES
from dedup.data import segment_list, load_strength, encodes_of
from dedup.evaluate import native_frames
from dedup.gpu_gate import Slice
from dedup.labels import effective
from dedup.model import DedupNet
from dedup.tiers import TIER, ENC2TIER
from dedup.video import to_work, to_work_u8

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test"); ap.add_argument("--tag", required=True); ap.add_argument("--model", default=""); ap.add_argument("--baselines", action="store_true")
ap.add_argument("--window", type=int, default=0, help="pairs per encode (0 = whole segment)"); ap.add_argument("--encodes", default=""); ap.add_argument("--per_tier", type=int, default=0)
ap.add_argument("--decoders", type=int, default=4); ap.add_argument("--hold", type=int, default=6, help="windows buffered in RAM before a GPU slice")
args = ap.parse_args()
out = Path("data/scores") / args.tag; out.mkdir(parents=True, exist_ok=True)
dev = "cuda"

items = []
for seg in segment_list(args.split):
    encs, t0 = encodes_of(seg); idx, _ = load_strength(seg); rng = random.Random(str(seg))
    names = {f.stem: f for f, _ in encs if f.stem in ENC2TIER}
    if args.encodes: sel = [e for e in args.encodes.split(",") if e in names]
    elif args.per_tier: sel = [e for t, es in TIER.items() for e in rng.sample([x for x in es if x in names], min(args.per_tier, len([x for x in es if x in names])))]
    else: sel = sorted(names)
    first = int(idx[0]) - 1; last = int(idx[-1])
    if args.window and last - first > args.window:
        first = rng.randint(first, last - args.window); last = first + args.window
    for e in sel:
        dst = out / f"{seg.parent.name}.{seg.name}.{e}.npz"
        if not dst.exists(): items.append((seg, names[e], t0 if e.startswith("re_") else None, first, last, dst))
print(len(items), "encode windows to score", flush=True)

q = queue.Queue(maxsize=args.hold); todo = queue.Queue()
for it in items: todo.put(it)
def decoder():
    while True:
        try: it = todo.get_nowait()
        except queue.Empty: return
        seg, enc, t0, first, last, dst = it
        try:
            fr = [(n, torch.from_numpy(a if args.baselines else to_work_u8(a))) for n, a in native_frames(enc, t0, first, last, threads=2)]
            q.put((it, fr))
        except Exception as ex:
            print("decode fail", enc, repr(ex)[:200], flush=True)
ths = [threading.Thread(target=decoder, daemon=True) for _ in range(args.decoders)]
for t in ths: t.start()

model = None
if args.model:
    ck = torch.load(args.model, map_location="cpu"); a = ck["args"]
    model = DedupNet(tuple(int(x) for x in a["width"].split(",")), tuple(int(x) for x in a["blocks"].split(","))).eval()
    model.load_state_dict(ck["model"])

@torch.no_grad()
def process(it, fr):
    seg, enc, t0, first, last, dst = it
    idx, cells = load_strength(seg); pos = {int(n): k for k, n in enumerate(idx)}
    res = dict(n=[], logit=[], **{k: [] for k in (BASELINES if args.baselines else {})})
    prev = None; wa, wb = [], []
    for n, u8 in fr:
        full = u8.to(dev).permute(2, 0, 1)[None].float()
        work = (to_work(full).round_().clamp_(0, 255).div_(255) if args.baselines else full / 255) if model is not None else None
        if prev is not None and n == prev[0] + 1 and n in pos:
            res["n"].append(n)
            if args.baselines:
                for k, (fn, _, _) in BASELINES.items(): res[k].append(fn(prev[1], full))
            if model is not None: wa.append(prev[2]); wb.append(work)
        prev = (n, full, work)
    if model is not None and wa:
        for i in range(0, len(wa), 32):
            with torch.autocast("cuda", dtype=torch.float16):
                lg, _ = model(torch.cat(wa[i:i + 32]).contiguous(memory_format=torch.channels_last), torch.cat(wb[i:i + 32]).contiguous(memory_format=torch.channels_last))
            res["logit"] += lg.float().cpu().tolist()
    ns = np.array(res["n"]); k = np.array([pos[int(n)] for n in ns], dtype=int)
    E = np.asarray(cells[k], dtype=np.float32).reshape(len(k), -1).max(1) if len(k) else np.zeros(0)
    np.savez(dst, n=ns, strength=E, **{kk: np.array(v, np.float32) for kk, v in res.items() if kk != "n" and len(v)})

sl = Slice(); done = 0; t00 = time.time(); gpu_t = 0.0
if model is not None:
    sl.acquire(); model = model.to(dev).to(memory_format=torch.channels_last); sl.release()
while done < len(items):
    # wait until enough windows are buffered (or decoders are finished)
    while q.qsize() < min(args.hold, len(items) - done) and any(t.is_alive() for t in ths): time.sleep(0.2)
    if q.empty():
        if not any(t.is_alive() for t in ths): break
        continue
    sl.acquire(); t = time.time()
    while not q.empty() and not sl.expired():
        it, fr = q.get(); process(it, fr); done += 1
    gpu_t += time.time() - t; sl.release()
    print(f"{done}/{len(items)} gpu_time={gpu_t:.0f}s wall={time.time() - t00:.0f}s lockwait={sl.waited:.0f}s", flush=True)
print("done", flush=True)
