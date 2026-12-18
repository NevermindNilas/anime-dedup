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
from dedup.labels import EncodeAware, encode_rms, to_grid
from dedup.model import DedupNet
from dedup.tiers import TIER, ENC2TIER
from dedup.video import to_work, to_work_u8

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test"); ap.add_argument("--tag", required=True); ap.add_argument("--model", default=""); ap.add_argument("--baselines", action="store_true")
ap.add_argument("--window", type=int, default=0, help="pairs per encode (0 = whole segment)"); ap.add_argument("--encodes", default=""); ap.add_argument("--per_tier", type=int, default=0)
ap.add_argument("--chain", action="store_true", help="also score against the last kept frame (how the detector runs in a pipeline)")
ap.add_argument("--decoders", type=int, default=4); ap.add_argument("--hold", type=int, default=12, help="frame chunks buffered in RAM before a GPU slice")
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

CHUNK = 64   # frames per queue entry; memory stays bounded: (hold + decoders) * CHUNK frames
q = queue.Queue(maxsize=args.hold); todo = queue.Queue()
for k, it in enumerate(items): todo.put((k, it))
def decoder():
    while True:
        try: k, it = todo.get_nowait()
        except queue.Empty: return
        seg, enc, t0, first, last, dst = it
        try:
            buf = []
            for n, a in native_frames(enc, t0, first, last, threads=2):
                buf.append((n, torch.from_numpy(a if args.baselines else to_work_u8(a))))
                if len(buf) >= (16 if args.baselines else CHUNK): q.put((k, buf, False)); buf = []
            q.put((k, buf, True))
        except Exception as ex:
            print("decode fail", enc, repr(ex)[:200], flush=True); q.put((k, [], True))
ths = [threading.Thread(target=decoder, daemon=True) for _ in range(args.decoders)]
for t in ths: t.start()

model = None
if args.model:
    ck = torch.load(args.model, map_location="cpu"); a = ck["args"]
    model = DedupNet(tuple(int(x) for x in a["width"].split(",")), tuple(int(x) for x in a["blocks"].split(","))).eval()
    model.load_state_dict(ck["model"])

class State:
    """Scoring state of one encode window, fed chunk by chunk."""
    def __init__(self, it):
        self.it = it; seg = it[0]
        self.idx, self.cells = load_strength(seg); self.pos = {int(n): k for k, n in enumerate(self.idx)}
        self.res = dict(n=[], logit=[], **{k: [] for k in (BASELINES if args.baselines else {})})
        self.prev = None; self.ea = EncodeAware(); self.st = []; self.ref = None; self.chain = []

    @torch.no_grad()
    def feed(self, fr):
        res, pos = self.res, self.pos; wa, wb = [], []
        for n, u8 in fr:
            full = u8.to(dev).permute(2, 0, 1)[None].float()
            work = to_work(full).round().clamp(0, 255) / 255 if args.baselines else full / 255   # model-only runs get work-res frames; never in-place: to_work may return its input
            yl = (0.299 * work[0, 0] + 0.587 * work[0, 1] + 0.114 * work[0, 2]) * 255
            prev = self.prev
            if prev is not None and n == prev[0] + 1 and n in pos:
                res["n"].append(n)
                gh, gw = -(-yl.shape[0] // 16), -(-yl.shape[1] // 16)
                m = to_grid(torch.from_numpy(np.asarray(self.cells[pos[n]], dtype=np.float32)).to(dev), gh, gw)
                self.st.append(self.ea.step(m, encode_rms(prev[3], yl, gh, gw)).max())
                if args.baselines:
                    for k, (fn, _, _) in BASELINES.items(): res[k].append(fn(prev[1], full))
                if model is not None: wa.append(prev[2]); wb.append(work)
                if args.chain and model is not None:
                    if self.ref is None: self.ref = prev[2]
                    with torch.autocast("cuda", dtype=torch.float16):
                        cl = model(self.ref.contiguous(memory_format=torch.channels_last), work.contiguous(memory_format=torch.channels_last))[0].float().item()
                    self.chain.append(cl)
                    if cl > 0: self.ref = work
            else:
                self.ea.reset(); self.ref = None
            self.prev = (n, full if args.baselines else None, work, yl)
        for i in range(0, len(wa), 32):
            with torch.autocast("cuda", dtype=torch.float16):
                lg, _ = model(torch.cat(wa[i:i + 32]).contiguous(memory_format=torch.channels_last), torch.cat(wb[i:i + 32]).contiguous(memory_format=torch.channels_last))
            res["logit"] += lg.float().cpu().tolist()

    def finish(self):
        res = self.res; ns = np.array(res["n"]); k = np.array([self.pos[int(n)] for n in ns], dtype=int)
        E0 = np.asarray(self.cells[k], dtype=np.float32).reshape(len(k), -1).max(1) if len(k) else np.zeros(0)
        st = torch.stack(self.st).float().cpu().numpy() if self.st else np.zeros(0, np.float32)
        if self.chain: res["chain"] = self.chain
        np.savez(self.it[5], n=ns, strength=st, master=E0, **{kk: np.array(v, np.float32) for kk, v in res.items() if kk != "n" and len(v)})

sl = Slice(); done = 0; t00 = time.time(); gpu_t = 0.0
if model is not None:
    sl.acquire(); model = model.to(dev).to(memory_format=torch.channels_last); sl.release()
states = {}
while done < len(items):
    while q.qsize() < args.hold and any(t.is_alive() for t in ths): time.sleep(0.1)
    if q.empty():
        if not any(t.is_alive() for t in ths): break
        continue
    sl.acquire(); t = time.time()
    while not q.empty() and not sl.expired():
        k, fr, last = q.get()
        if k not in states: states[k] = State(items[k])
        states[k].feed(fr)
        if last:
            states.pop(k).finish(); done += 1
    gpu_t += time.time() - t; sl.release()
    if done % 20 == 0: print(f"{done}/{len(items)} gpu_time={gpu_t:.0f}s wall={time.time() - t00:.0f}s lockwait={sl.waited:.0f}s", flush=True)
print("done", flush=True)
