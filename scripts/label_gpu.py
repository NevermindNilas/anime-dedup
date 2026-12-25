"""Consensus labels for fetched segments, computed on the GPU straight from the decoded planes.

usage: label_gpu.py <root> [parallel segments] [--check]      root: data/v3 (or data with --check: compare against stored labels)
Same statistics as label.py + labels.cell_maps + labels.final_maps, but luma and chroma are taken from the decoded YUV
planes instead of a round trip through RGB on the CPU, and whole chunks of frames are processed per call.
Writes consensus.npz (idx, encodes, fps), cells.npy and strength_v3.npy into every segment directory.
"""
import argparse, ctypes, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import av, numpy as np, torch, torch.nn.functional as F
from av.codec.hwaccel import HWAccel
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.video import work_size
ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("par", nargs="?", type=int, default=5); ap.add_argument("--check", type=int, default=0); ap.add_argument("--stop", default="")
torch.cuda.set_per_process_memory_fraction(0.16)      # leave the card to training: fail here instead of starving other jobs
args = ap.parse_args(); ROOT = Path(args.root); T = 24; GPU = threading.Lock(); dev = "cuda"

class Enc:
    hw_now, hw_lock = 0, threading.Lock()
    def __init__(self, f, n0, n1, fps, hw=True):
        # the hardware decoder (bit-exact) takes 1080p H.264, and 1080p VP9 while it has room; the CPU decodes the rest
        with Enc.hw_lock: self.hw = hw and not args.check and (f.stem == "137" or f.stem == "248" and Enc.hw_now < 6); Enc.hw_now += self.hw
        self.c = av.open(str(f), hwaccel=HWAccel("cuda", allow_software_fallback=True)) if self.hw else av.open(str(f)); s = self.c.streams.video[0]
        if not self.hw: s.codec_context.thread_type = "AUTO"; s.codec_context.thread_count = 3
        self.h, self.w = s.codec_context.height, s.codec_context.width; self.tb = float(s.time_base); self.fps, self.n0, self.n1 = fps, n0, n1
        self.it = self.c.decode(s); h, w = self.h, self.w; self.ch, self.cw = (h + 1) // 2, (w + 1) // 2
        self.y = torch.empty((T, h, w), dtype=torch.uint8).pin_memory(); self.uv = torch.empty((T, 2, self.ch, self.cw), dtype=torch.uint8).pin_memory()
        self.yn, self.uvn = self.y.numpy(), self.uv.numpy(); self.uvi = self.uvn.reshape(T, self.ch, 2 * self.cw); self.nv12 = False; self.size = work_size(h, w); self.cs, self.full = 2, 0
    def fill(self):
        ns = []
        while len(ns) < T:
            try: f = next(self.it)
            except (StopIteration, av.error.EOFError): break
            if f.pts is None: continue
            n = int(round(f.pts * self.tb * self.fps))
            if n < self.n0: continue
            if n >= self.n1: break
            if f.format.name == "nv12":
                k = len(ns); p = f.planes; np.copyto(self.yn[k], np.frombuffer(p[0], np.uint8).reshape(-1, p[0].line_size)[:self.h, :self.w]); c = np.frombuffer(p[1], np.uint8).reshape(-1, p[1].line_size)[:self.ch, :2 * self.cw]
                self.uvi[k] = c; self.nv12 = True; self.cs = int(f.colorspace); self.full = int(f.color_range == 2); ns.append(n); continue
            if f.format.name not in ("yuv420p", "yuvj420p"): raise ValueError("pixel format " + f.format.name)
            k = len(ns); p = f.planes; self.cs = int(f.colorspace); self.full = int(f.color_range == 2)
            np.copyto(self.yn[k], np.frombuffer(p[0], np.uint8).reshape(-1, p[0].line_size)[:self.h, :self.w])
            for j in (0, 1): np.copyto(self.uvn[k, j], np.frombuffer(p[1 + j], np.uint8).reshape(-1, p[1 + j].line_size)[:self.ch, :self.cw])
            ns.append(n)
        return ns
    def close(self):
        self.c.close()
        with Enc.hw_lock: Enc.hw_now -= self.hw
        self.hw = False
    def to_pool(self, t, slot0):
        """The t decoded frames of this chunk -> RGB at working resolution in the shared pool, starting at slot0."""
        y = self.y[:t].to(dev, non_blocking=True); uv = self.uv[:t].to(dev, non_blocking=True); c = self.ch * self.cw
        LIB.dd_planes_to_pool(vp(y.data_ptr()), vp(uv.data_ptr()), vp(uv.data_ptr() + c), 2 if self.nv12 else 0, self.cs, self.full, t, self.h, self.w, ll(self.w), ll(self.cw * (2 if self.nv12 else 1)),
                              ll(self.h * self.w), ll(2 * c), vp(POOL.data_ptr()), CAP, slot0, *self.size, None, vp(STREAM))
        return y, uv                                   # keep the uploads alive until the caller has read the result

vp, ll = ctypes.c_void_p, ctypes.c_longlong; LIB = ctypes.CDLL(str(Path(__file__).resolve().parents[1] / "cuda/lib/libdd_label.so")); LIB.dd_consensus_scratch.restype = ll
CAP = 8 * (T + 1); torch.cuda.init(); STREAM = torch.cuda.current_stream().cuda_stream; POOL = torch.empty((CAP, 540 * 1300, 4), dtype=torch.uint8, device=dev); SCR = {}

def chunk(E, t, carry):
    """Cell maps and strength maps of the pairs of one chunk (carry: last frame of the previous chunk per encode, or None)."""
    H, W = E[0].size; n = len(E); S = T + 1; pool = POOL.view(-1)[:CAP * H * W * 4].view(CAP, H, W, 4); has = carry is not None; P = t - 1 + has
    hold = [e.to_pool(t, i * S + 1) for i, e in enumerate(E)]
    if has:
        for i in range(n): pool[i * S] = carry[i]
    new = torch.stack([pool[i * S + t] for i in range(n)])
    if P == 0: torch.cuda.synchronize(); return new, None, None
    gh, gw = -(-H // 8) // 2, -(-W // 8) // 2; cells = torch.empty((P, 3, gh, gw), dtype=torch.float16, device=dev); st = torch.empty((P, gh, gw), dtype=torch.float16, device=dev)
    k = int(LIB.dd_consensus_scratch(n, P, H, W)); scr = SCR.get("s"); scr = SCR["s"] = scr if scr is not None and scr.numel() >= k else torch.empty(k, dtype=torch.uint8, device=dev)
    LIB.dd_consensus(vp(POOL.data_ptr()), (ctypes.c_int * n)(*[i * S + 1 - has for i in range(n)]), n, P, H, W, None, None, None, vp(cells.data_ptr()), vp(st.data_ptr()), vp(scr.data_ptr()), vp(STREAM))
    r = new, cells.cpu().numpy(), st.cpu().numpy(); del hold; return r

def run(seg, hw=True):
    meta = json.load(open(seg.parent / "meta.json")); t0, t1 = meta["segments"][int(seg.name[1:])]
    files = [f for f in sorted(seg.glob("*.mkv")) if not f.stem.startswith("re_") and f.stem in ("136", "137", "247", "248", "398", "399") + (("271", "313", "400", "401") if args.check else ())]
    c = [av.open(str(f)) for f in files]; info = [(x.streams.video[0].codec_context.height, float(x.streams.video[0].average_rate or x.streams.video[0].guessed_rate)) for x in c]; [x.close() for x in c]
    use = [f for f, (h, _) in zip(files, info) if h >= 720]
    if len(use) < 4: return f"too few encodes ({len(use)})"
    fps = [r for (h, r) in info if h >= 720][0]; n0, n1 = int(round(t0 * fps)), int(round(t1 * fps)); E = [Enc(f, n0, n1, fps, hw) for f in use]; carry = last = None; idx, cells, strg = [], [], []
    try:
     with ThreadPoolExecutor(len(E)) as ex:
        while True:
            N = list(ex.map(Enc.fill, E)); t = min(map(len, N))
            if t == 0: break
            if any(x[:t] != N[0][:t] for x in N): return "misaligned"
            if len({e.size for e in E}) != 1: return "encodes differ in shape"
            with GPU, torch.no_grad(): carry, cm, sm = chunk(E, t, carry)
            ns = ([last] if last is not None else []) + N[0][:t]; last = ns[-1]
            if cm is not None: ok = [k for k in range(1, len(ns)) if ns[k] == ns[k - 1] + 1]; idx += [ns[k] for k in ok]; cells.append(cm[[k - 1 for k in ok]]); strg.append(sm[[k - 1 for k in ok]])
            if t < T: break
    finally:
        for e in E: e.close()
    if len(idx) < 100: return f"short ({len(idx)})"
    cells = np.concatenate(cells); S = np.concatenate(strg)
    if args.check:
        old = np.load(seg / "strength_v3.npy").astype(np.float32); oi = np.load(seg / "consensus.npz")["idx"].tolist(); common = [(idx.index(n), k) for k, n in enumerate(oi) if n in set(idx)]
        a = S.astype(np.float32)[[x for x, _ in common]]; b = old[[y for _, y in common]]; lab = lambda s: np.where(s > 2.5, 1, np.where(s < 0.35, 0, -1)); fa, fb = lab(a.reshape(len(a), -1).max(1)), lab(b.reshape(len(b), -1).max(1))
        return f"check max |diff| {np.abs(a-b).max():.3f} pairs {len(a)} of {len(oi)}: frame labels equal {(fa == fb).mean():.4f}, changed<->duplicate flips {((fa == 1) & (fb == 0) | (fa == 0) & (fb == 1)).sum()}, cell labels equal {(lab(a) == lab(b)).mean():.5f}, median |rel diff| {np.median(np.abs(a - b) / (b + 0.05)):.4f}, dup {(fb == 0).mean():.3f}/{(fa == 0).mean():.3f}"
    for name, arr in (("cells.npy", cells), ("strength_v3.npy", S)):
        tmp = seg / ("tmp_" + name); np.save(tmp, arr); os.replace(tmp, seg / name)
    tmp = seg / "consensus.tmp.npz"; np.savez(tmp, idx=np.array(idx), encodes=np.array([f.stem for f in use]), fps=fps); os.replace(tmp, seg / "consensus.npz")
    m = S.reshape(len(S), -1).max(1); return f"ok pairs={len(idx)} encodes={len(use)} changed={(m > 2.5).mean():.2f} dup={(m < 0.35).mean():.2f}"

def safe(s):
    t = time.time()
    try:
        try: r = run(s)
        except av.error.FFmpegError: r = run(s, False)      # no room on the video engine: decode everything on the CPU
    except Exception as e: r = "ERROR " + repr(e)[:200]
    if not args.check and not r.startswith("ok"): (s / "consensus.fail").write_text(r)
    print(f"{time.strftime('%H:%M:%S')} {s.parent.name}/{s.name} {r} ({time.time() - t:.1f}s)", flush=True); return r
if args.check:
    S = [s for s in sorted(ROOT.glob("seg/*/s*")) if (s / "strength_v3.npy").exists()][:: max(1, 460 // args.check)][:args.check]
    with ThreadPoolExecutor(args.par) as ex: list(ex.map(safe, S))
else:
    done = set(); prio = {v["id"]: (v["split"] == "train") for v in json.load(open(ROOT / "meta/videos.json"))}; t00 = time.time(); n = 0
    while not (args.stop and Path(args.stop).exists()):
        todo = [s for m in ROOT.glob("seg/*/meta.json") for s in sorted(m.parent.glob("s*")) if s not in done and not (s / "consensus.npz").exists() and not (s / "consensus.fail").exists()]
        todo.sort(key=lambda s: prio.get(s.parent.name, True)); todo = todo[:40]
        if not todo: time.sleep(5); continue
        done.update(todo)
        with ThreadPoolExecutor(args.par) as ex: list(ex.map(safe, todo))
        n += len(todo); print(f"-- {n} segments, {(time.time() - t00) / n:.2f} s each", flush=True)
