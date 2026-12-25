"""DedupNet v3 training: every stage after the entropy decoder runs in hand-written CUDA kernels.

  C++ decoder threads (cuda/loader.cpp) -> pinned planes -> cuda/ingest.cu: colour conversion, downscale, encode-aware labels
  -> frame rings in VRAM (dedup/pool.py) -> descriptors only -> cuda/wgrad.cu, conv.cu, head.cu: the whole training step (dedup/engine.py)

The learning rate follows the wall clock, so a run ends when it is meant to end, however fast the machine is.
usage: train_v3.py --name v3a --minutes 60 [--roots data,data/v3] [--width 16,32,64,128 --blocks 1,2,2]
"""
import argparse, ctypes, json, math, os, re as re_, sys, threading, time, zipfile
from collections import deque
from pathlib import Path
import numpy as np, torch
from dedup.engine import TrainEngine
from dedup.gpu_gate import Slice
from dedup.labels import T_HI, T_LO
from dedup.loader import Loader, Schedule, segment_dirs
from dedup.model_v3 import DedupNetV3, macs
from dedup.pool import FramePool, Layout

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--minutes", type=float, default=60); ap.add_argument("--roots", default="data,data/v3")
ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=2.5e-3); ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--warm", type=float, default=0.03)
ap.add_argument("--width", default="16,32,64,128"); ap.add_argument("--blocks", default="1,2,2"); ap.add_argument("--head", type=int, default=64); ap.add_argument("--cell_w", type=float, default=0.5)
ap.add_argument("--ema", type=float, default=0.9995); ap.add_argument("--max_norm", type=float, default=5.0)
ap.add_argument("--pool_gb", type=float, default=11.0); ap.add_argument("--threads", type=int, default=20); ap.add_argument("--nvdec", type=int, default=3); ap.add_argument("--nice", type=int, default=5)
ap.add_argument("--p_far", type=float, default=0.4); ap.add_argument("--far_depth", type=int, default=24); ap.add_argument("--mix", default="0.5,0.04,0.28,0.18"); ap.add_argument("--p_focus", type=float, default=0.6, help="share of the decoding jobs placed around weak changes and duplicates"); ap.add_argument("--p_low", type=float, default=0.0, help="share of the decoding jobs that take a low-quality file (360p, 480p, low-bitrate re-encodes) where there is one"); ap.add_argument("--exclude", default="data/v3/meta/exclude.json", help="segments and videos that must not be trained on"); ap.add_argument("--restart", action="store_true", help="with --resume: a new learning rate schedule"); ap.add_argument("--shares", default="0.62,0.21,0.17"); ap.add_argument("--p_re", type=float, default=0.3, help="share of the decoding jobs that read our own re-encodes"); ap.add_argument("--run", type=int, default=48)
ap.add_argument("--evals", type=int, default=8); ap.add_argument("--val", default="", help="directory of cached pairs; reading it takes minutes, scripts/score_fast.py on the checkpoints says more"); ap.add_argument("--arena_gb", type=float, default=2.5); ap.add_argument("--init", default=""); ap.add_argument("--resume", default=""); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_steps", type=int, default=0, help="end after this many frame pairs, if that comes before --minutes")
args = ap.parse_args()
run = Path("runs") / args.name; run.mkdir(parents=True, exist_ok=True); torch.manual_seed(args.seed)
width, blocks = [tuple(int(x) for x in s.split(",")) for s in (args.width, args.blocks)]
MODEL_ARGS = dict(arch="v3", width=args.width, blocks=args.blocks, head=args.head, ctx=True); json.dump(vars(args) | MODEL_ARGS, open(run / "args.json", "w"))

MAIN = [(540, 960), (480, 854), (360, 640)]
shapes, skipped = {}, set(); EXCLUDE = set(json.load(open(args.exclude))["train"]) if args.exclude and Path(args.exclude).exists() else set()
def new_segments():
    """Labelled training segments that are not in use yet. Other aspect ratios (a few videos) would need rings and buffers of their own and are left out."""
    out = []
    for r in args.roots.split(","):
        for s in segment_dirs(Path(r).resolve(), "train"):
            if s in shapes or s in skipped or s.parent.name in EXCLUDE or f"{s.parent.name}/{s.name}" in EXCLUDE or not (s / "strength_v3.npy").exists(): continue
            try: m = np.load(s / "strength_v3.npy", mmap_mode="r").shape
            except (OSError, ValueError): continue                   # being written, comes with the next scan
            if m[1:] in ((33, 60), (34, 60)): shapes[s] = m; out.append(s)
            else: skipped.add(s)
    return out
segs = new_segments()
def dataset(): return f"{len(shapes)} training segments, {sum(m[0] for m in shapes.values())} labelled frame pairs ({len(skipped)} segments of other aspect ratios left out)"
print(dataset(), flush=True)

model = DedupNetV3(width, blocks, head=args.head)
if args.init: model.load_state_dict(torch.load(args.init, map_location="cpu")["model"])
print(f"params {sum(p.numel() for p in model.parameters())}, {macs(width, blocks):.0f} MMAC per 540p pair", flush=True)
sl = Slice(); sl.acquire()
eng = TrainEngine(model, args.bs, MAIN, cell_w=args.cell_w, wd=args.wd, max_norm=args.max_norm, ema=args.ema)
at = 0.0                                                            # position in the schedule, 0..1
if args.resume:
    st = torch.load(args.resume, map_location="cpu"); eng.load_state(st); at = 0.0 if args.restart else st.get("at", 0.0)
    if at >= 1: sys.exit(f"{args.resume} is a finished run: add --restart for a new schedule")
    print(f"resumed at step {eng.steps}, {100 * at:.0f} % of the schedule" + ("" if "at" in st or args.restart else " (the file does not say where it was)"), flush=True)
pool = FramePool(args.pool_gb, shares=dict(zip(MAIN, [float(x) for x in args.shares.split(",")])), mix=[float(x) for x in args.mix.split(",")], p_far=args.p_far, far_depth=args.far_depth, guard=384, seed=args.seed)
ld = Loader(threads=args.threads, nvdec=args.nvdec, nice=args.nice, chunk=28, overlap=4, bytes=int(args.arena_gb * 2 ** 30))
RE_NAME = re_.compile(r"re_(x264|x265|svtav1|vp9)_(\w+?)_crf(\d+)"); LOW_IDS = {"134", "135", "243", "244", "396", "397"}
class Mixed(Schedule):
    """A fixed share of re-encoded files, and p_focus of the windows around a pair of a rare kind: the labels are known before decoding,
    weak changes are 5 % and duplicates 18 % of all pairs, but they fill 28 % and 50 % of a batch."""
    def __init__(self, segs, **k): self.focus, self.pick = ({}, {}), (([], [], {}), ([], [], {})); super().__init__(segs, **k)
    def add(self, segments):
        for seg in map(Path, segments):
            if seg in self._seen: continue
            m = np.load(seg / "strength_v3.npy", mmap_mode="r"); x = np.asarray(m, dtype=np.float32).reshape(len(m), -1).max(1); n = np.load(seg / "consensus.npz")["idx"]
            for d, m in zip(self.focus, ((x > T_HI) & (x < 8), x < T_LO)):
                if m.sum() >= 3: d[seg] = n[m]
        self.pick = tuple((list(d), np.cumsum([len(v) ** 0.5 for v in d.values()]).tolist(), d) for d in self.focus); super().add(segments)      # one assignment: the feeder thread reads it at any time
    def next(self):
        rng = self.rng; re = rng.random() < args.p_re
        for i in range(2000):
            if i == 200: re = not re                                  # none of this kind (no re-encodes were made): take the other
            hint = None; names, cum, focus = self.pick[int(rng.random() > 0.65)]
            if rng.random() < args.p_focus and names: seg = rng.choices(names, cum_weights=cum)[0]; hint = int(rng.choice(focus[seg]))
            else: seg = rng.choice(self.segments)
            try: files, first, last, t0, _ = self._segment(seg)
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile): continue
            files = [f for f, r in files if r == re]
            if not files: continue
            if rng.random() < args.p_low: files = [f for f in files if low_quality(f)] or files
            j = self.window(seg, rng.choice(files), first, last, t0 if re else None, hint)
            if j is not None: return j
        raise RuntimeError("no usable encodes")
    def window(self, seg, path, first, last, t0, hint=None):
        if hint is None: return super().window(seg, path, first, last, t0)
        rng = self.rng; at = max(first, hint - rng.randint(6, self.run - 6)); self.rng = Fixed(at)
        try: return super().window(seg, path, first, last, t0)
        finally: self.rng = rng
def low_quality(f):
    f = str(f).rsplit("/", 1)[1].rsplit(".", 1)[0]; m = RE_NAME.match(f)
    return m[2] == "480" or int(m[3]) >= dict(x264=27, x265=29, svtav1=40, vp9=44)[m[1]] if m else f in LOW_IDS
class Fixed:
    def __init__(self, v): self.v = v
    def randint(self, a, b): return min(max(self.v, a), b)
sched = Mixed(segs, run=args.run, seed=args.seed)

# ---- ingest thread: chunks -> pool -------------------------------------------------------------------------
maps, first_of, stop, fed, dropped, err = {}, {}, threading.Event(), [0, 0], [0], []
def master_of(seg, n0, count):
    e = maps.get(seg)
    if e is None:
        idx = np.load(seg / "consensus.npz")["idx"]; pos = np.full(int(idx[-1]) - int(idx[0]) + 2, -1, np.int64); pos[idx - idx[0]] = np.arange(len(idx))
        e = maps[seg] = (int(idx[0]), pos, np.load(seg / "strength_v3.npy", mmap_mode="r"))
    i0, pos, m = e
    k = np.arange(n0 + 1, n0 + count) - i0; p = np.where((k >= 0) & (k < len(pos) - 1), pos[np.clip(k, 0, len(pos) - 1)], -1); out = np.full((count - 1, *m.shape[1:]), -1, np.float16); ok = p >= 0
    out[ok] = m[p[ok]]; return out, n0 <= i0 - 1
def ingest():
    hold = deque()
    try:
        while not stop.is_set():
            while hold and hold[0][0].query(): hold.popleft()[1].release()
            if not sl.held: time.sleep(0.005); continue               # another program has the GPU: no uploads, the decoders fill the arena meanwhile
            for c in ld.poll(8, timeout=0.01):
                if c.count < 6 or c.tag is None: c.release(); dropped[0] += 1; continue
                master, at_start = master_of(c.tag.seg, c.n0, c.count); lay = Layout.make(c.height, c.width, "yuv420p10le" if c.bits > 8 else "yuv420p")
                warm = 0 if c.index == 0 and at_start else 3
                ev = pool.add_run(c.tensor().view(-1), master, lay, colorspace=c.colorspace, full_range=c.range == 2, warm=warm); hold.append((ev, c)); fed[0] += c.fresh; fed[1] += 1
    except BaseException as e:
        err.append(e); raise
def rescan():                                                      # segments labelled while training runs join the schedule
    while not stop.wait(60):
        try:
            new = new_segments()
            for s in new:
                try: sched.add([s])
                except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e: shapes.pop(s, None); print("rescan, tried again later:", s, repr(e), flush=True)
            if new: print(dataset(), flush=True)
        except (OSError, ValueError, KeyError) as e: print("rescan:", repr(e), flush=True)
threading.Thread(target=ingest, daemon=True).start(); threading.Thread(target=rescan, daemon=True).start(); ld.start(sched)

# ---- validation on the cached pairs of the old validation split ----------------------------------------------
val = []
for f in sorted(Path(args.val).glob("s_*.npy")) if args.val else ():
    a, b, s = [np.load(f.with_name(x + f.name[1:]), mmap_mode="r") for x in "abs"]
    if tuple(a.shape[-2:]) in MAIN: val.append((a, b, np.asarray(s)))
def validate(ema=True):
    if not val: return {}
    L, S = [], []
    for a, b, s in val:
        H, W = a.shape[-2:]; B = min(args.bs, 48); fr = torch.zeros(2 * B, H, W, 4, dtype=torch.uint8, device="cuda"); d = torch.zeros(B, 8, dtype=torch.int32, device="cuda"); d[:, 0] = torch.arange(B); d[:, 1] = torch.arange(B) + B
        for i in range(0, len(s), B):
            n = min(B, len(s) - i)
            for k, x in ((0, a), (B, b)): fr[k:k + n, :, :, :3] = torch.from_numpy(np.array(x[i:i + n])).cuda().permute(0, 2, 3, 1)
            L.append(eng.evaluate(fr, d[:n], None, ema=ema)[0].float().cpu().numpy().copy())
        S.append(s)
    L, S = np.concatenate(L), np.concatenate(S); c, d, w = S > T_HI, S < T_LO, (S > T_HI) & (S < 6)
    best = max((min((L[c] > t).mean(), (L[d] <= t).mean()), t) for t in np.unique(L[c | d]))
    return dict(keep=float((L[c] > 0).mean()), dup=float((L[d] <= 0).mean()), best_min=float(best[0]), best_t=float(best[1]), weak_rank_err=float(1 - (L[w][:, None] > L[d][None]).mean()))
def save(name, v):
    torch.save(dict(model=eng.state_dict(ema=True), args=MODEL_ARGS, step=eng.steps, val=v), run / f"{name}.pt.tmp"); os.replace(run / f"{name}.pt.tmp", run / f"{name}.pt")
    torch.save(eng.save_state() | dict(at=x), run / "state.pt.tmp"); os.replace(run / "state.pt.tmp", run / "state.pt")

t_start = time.time()
while pool.available((540, 960)) < 8 * args.bs:
    if err: raise err[0]
    if time.time() - t_start > 120: raise SystemExit("no training data arrives")
    time.sleep(0.05)
print(f"first pairs after {time.time() - t_start:.1f}s", flush=True)
total = args.minutes * 60; t0 = time.time() - at * total; done = int(at * args.max_steps); hist = []; next_eval = int(at * args.evals) + 1; tl = time.time(); sl0 = eng.steps; f0 = 0; ring_ev = deque(); starved = 0
def lr_at(x): return args.lr * (x / args.warm if x < args.warm else 0.5 * (1 + math.cos(math.pi * min((x - args.warm) / (1 - args.warm), 1))) + 1e-3)
while True:
    now = time.time(); x = (now - t0) / total
    if args.max_steps: x = max(x, done / args.max_steps)
    if x >= 1: break
    if err: raise err[0]
    if sl.expired(): sl.release(); sl.acquire()
    b = pool.sample(args.bs)
    if b is None: starved += 1; time.sleep(0.001); continue
    eng.step(b.frames, b.desc, b.labels, lr_at(x)); done += args.bs; ring_ev.append(torch.cuda.current_stream().record_event())
    if len(ring_ev) > 6: ring_ev.popleft().synchronize()             # stay at most 6 steps ahead of the GPU (a busy CPU may stall this thread for 100 ms)
    hist += eng.metrics()
    if now - tl > 20 and hist:
        g = lambda k: float(np.nanmean([h[k] for h in hist])); st = pool.stats(); dt = now - tl
        print(f"{now - t0:5.0f}s step {eng.steps} {(eng.steps - sl0) * args.bs / dt:.0f} pairs/s fresh {(fed[0] - f0) / dt:.0f} frames/s | loss {g('loss'):.4f} frame {g('loss_f'):.4f} cell {g('loss_c'):.4f} keep {g('keep'):.4f} dup {g('dup'):.4f} norm {g('norm'):.2f} skipped {hist[-1]['skipped']} lr {lr_at(x):.1e} | "
              f"uses {' '.join(f'{k[0]}:{v['uses']:.1f}' for k, v in st.items())} starved {starved} lockwait {sl.waited:.0f}s files dropped {len(sched.bad)}", flush=True)
        json.dump(dict(t=now - t0, step=eng.steps, loss=g("loss"), loss_f=g("loss_f")), open(run / "progress.jsonl", "a")); open(run / "progress.jsonl", "a").write("\n"); hist = []; tl = now; sl0 = eng.steps; f0 = fed[0]; starved = 0
    if x >= next_eval / args.evals:
        v = validate(); print(f"VAL {now - t0:.0f}s step {eng.steps} {json.dumps({k: round(z, 5) for k, z in v.items()})}", flush=True); save("last", v); next_eval += 1
v = validate(); print(f"VAL final ema {json.dumps({k: round(z, 5) for k, z in v.items()})}\nVAL final raw {json.dumps({k: round(z, 5) for k, z in validate(False).items()})}", flush=True); save("final", v)
print(f"done: {eng.steps} steps, {done} pairs in {time.time() - t0:.0f}s, {fed[0]} fresh frames in {fed[1]} runs, decoder {ld.stats()}", flush=True)
stop.set(); sl.release(); os._exit(0)
