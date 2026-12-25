"""Score benchmark encodes with one or more models, previous-frame mode and last-kept mode together.

usage: score_fast.py --split test --tag T --models v3=weights/dedupnet_v3.pt[,v2=weights/dedupnet_v2.pt] [--root data] [--window 360] [--per_tier 2] [--procs 16] [--limit N]
Same frames, windows and labels as score.py, but decoding runs in C++ threads, colour conversion and downscaling in the ingest kernel (same pixels) and the
last-kept chains of many encodes advance in lockstep as one batch, so the GPU works on batches instead of single pairs.
output: data/scores/<tag>[_<model>]/<vid>.<seg>.<enc>.npz with n, strength, master, logit, chain
"""
import argparse, hashlib, json, os, random, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dedup.data as DD
from dedup.labels import T_HI, U_VALUE, SHOWN_FRAC, PEND_AGE, ARRIVE_MIN, to_grid
from dedup.tiers import TIER, ENC2TIER
from dedup.loader import ERRORS, Info, Job, Loader
from dedup.pool import Layout, planes_to_pool
from dedup.video import work_size
CH = 24                                                              # frames per chunk

def load_model(path):
    path, _, offset = path.partition("@")                            # path@-1.5: calibration offset added to the logit
    ck = torch.load(path, map_location="cpu"); ck["model"]["fc2.bias" if "fc2.bias" in ck["model"] else "agg.2.bias"] += float(offset or 0); a = ck["args"]; w, b = [tuple(int(x) for x in a[k].split(",")) for k in ("width", "blocks")]
    if a.get("arch") == "v3":
        from dedup.model_v3 import DedupNetV3
        m = DedupNetV3(w, b, head=a.get("head", 64), ctx=a.get("ctx", True))
    else:
        from dedup.model import DedupNet
        m = DedupNet(w, b)
    m.load_state_dict(ck["model"]); return m.eval().cuda().to(memory_format=torch.channels_last)

def folded_engine(m, sizes):
    """v1 / v2 on the v3 kernels: BatchNorm folded into the convolutions (the topology is the same, without the context shift)."""
    from dedup.engine import TrainEngine
    from dedup.model_v3 import DedupNetV3
    sd = m.state_dict(); w = [sd[k].shape[0] for k in ("stem.0.0.weight", "stem.1.0.weight", "d8.0.weight", "d16.0.weight")]; n = lambda q: len({k.split(".")[1] for k in sd if k.startswith(q + ".")})
    e = TrainEngine(DedupNetV3(w, (n("s4"), n("s8"), n("s16")), head=sd["agg.0.bias"].numel(), ctx=False), 64, sizes); old = lambda k: {"c1": "stem.0", "c2": "stem.1"}.get(k, k)
    for k, *_ in e.convs:
        W, g, b, mu, var = [sd[f"{old(k)}.{x}"].float() for x in ("0.weight", "1.weight", "1.bias", "1.running_mean", "1.running_var")]; g = g / (var + 1e-5).sqrt()
        e._t(e.eff, k + ".weight").copy_((W * g[:, None, None, None]).permute(0, 2, 3, 1).reshape(-1)); e._t(e.ema, k + ".bias").copy_(b - mu * g)
    for new, o in (("cell", "cell"), ("fc1", "agg.0"), ("fc2", "agg.2")):
        for x in (".weight", ".bias"): e._t(e.ema, new + x).copy_(sd[o + x].float().reshape(-1))
    plan = e._plan
    def without_ws(*a): p = plan(*a); p[0][:] = [c for c in p[0] if c[0] != "ws_fwd"]; return p
    e._plan = without_ws; return e

def encode_rms_batch(y, gh, gw):
    """encode_rms for consecutive frames of (t+1,H,W) luma -> (t,gh,gw)."""
    d2 = ((y[1:] - y[:-1]) ** 2)[:, None]; r = F.max_pool2d(F.avg_pool2d(F.avg_pool2d(d2, 8, 8, ceil_mode=True, count_include_pad=False), 2, 1).sqrt(), 3, 2, 1, ceil_mode=True)[:, 0, :gh, :gw]
    return F.pad(r[:, None], (0, gw - r.shape[2], 0, gh - r.shape[1]), mode="replicate")[:, 0] if r.shape[1:] != (gh, gw) else r

class Lane:
    def __init__(s, it):
        s.seg, s.enc, _, s.first, s.last, s.name = it; s.idx, s.maps = DD.load_strength(s.seg); s.pos = {int(n): i for i, n in enumerate(s.idx)}
        s.chunks = {}; s.next = 0; s.prev = None; s.ref = None; s.hist = None; s.out = defaultdict(list); s.done = False

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--tag", required=True); ap.add_argument("--models", required=True); ap.add_argument("--root", default="data")
    ap.add_argument("--window", type=int, default=0); ap.add_argument("--per_tier", type=int, default=0); ap.add_argument("--procs", type=int, default=16); ap.add_argument("--arena_gb", type=float, default=2.5); ap.add_argument("--nice", type=int, default=5); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--group", type=int, default=32, help="lanes per step; fewer need less GPU memory"); ap.add_argument("--torch", action="store_true", help="PyTorch for every model"); ap.add_argument("--lanes", type=int, default=64)
    a = ap.parse_args(); models = dict(m.split("=") for m in a.models.split(",")); offs = {m: float(p.partition("@")[2] or 0) for m, p in models.items()}; root = Path(a.root); t00 = time.time()
    vids = json.load(open(root / "meta/videos.json")); items = []
    for v in vids:
        if v["split"] != a.split or v.get("era") == "pre2000": continue
        for seg in sorted((root.resolve() / "seg" / v["id"]).glob("s*")):
            if not (seg / "consensus.npz").exists(): continue
            encs, t0 = DD.encodes_of(seg); idx, _ = DD.load_strength(seg); rng = random.Random(str(seg)); names = {f.stem: f for f, _ in encs if f.stem in ENC2TIER}
            sel = [e for t, es in TIER.items() for e in rng.sample([x for x in es if x in names], min(a.per_tier, len([x for x in es if x in names])))] if a.per_tier else sorted(names)
            first, last = int(idx[0]) - 1, int(idx[-1])
            if a.window and last - first > a.window: first = rng.randint(first, last - a.window); last = first + a.window
            items += [(seg, names[e], t0 if e.startswith("re_") else None, first, last, f"{seg.parent.name}.{seg.name}.{e}.npz") for e in sel]
    outs = {m: root / "scores" / (a.tag if len(models) == 1 else f"{a.tag}_{m}") for m in models}; [o.mkdir(parents=True, exist_ok=True) for o in outs.values()]
    for m, o in outs.items():                                        # existing files are kept, so they must come from the same weights, offset and windows
        me = dict(weights=hashlib.sha256(open(models[m].partition("@")[0], "rb").read()).hexdigest()[:16], offset=offs[m], window=a.window); f = o / "model.json"
        if f.exists() and json.load(open(f)) != me: sys.exit(f"{o} holds scores of {json.load(open(f))}, not {me}: use another --tag")
        if not f.exists() and any(o.glob("*.npz")): print(f"WARNING: {o} holds scores without a model.json, they are kept", flush=True)
        else: json.dump(me, open(f, "w"))
    items = [it for it in items if not all((o / it[5]).exists() for o in outs.values())]
    if a.limit: random.Random(0).shuffle(items); items = items[:a.limit]
    print(len(items), "encode windows", flush=True); torch.cuda.init(); todo = list(range(len(items)))[::-1]
    ld = Loader(threads=a.procs, nvdec=0, nice=a.nice, chunk=CH, overlap=2, bytes=int(a.arena_gb * 2 ** 30), depth=a.lanes)
    nets = {m: load_model(p) for m, p in models.items()}; torch.backends.cudnn.benchmark = False; lanes = {}; npairs = 0; ndone = 0
    from dedup.gpu_gate import Slice
    sl = Slice()
    SIZES = [(540, 960), (480, 854), (360, 640)]; engines = {}
    for m in nets:                                                   # everything runs on the forward kernels of the training engine; other frame sizes on PyTorch
        if a.torch: break
        from dedup.engine import TrainEngine
        engines[m] = TrainEngine(nets[m].cpu(), 64, SIZES) if type(nets[m]).__name__ == "DedupNetV3" else folded_engine(nets[m], SIZES); nets[m].cuda()
    def net(m, P, ia, ib):
        """Logits of the pairs (P[ia], P[ib]); P: (slots,H,W,4) uint8."""
        if m in engines and P.shape[1:3] in SIZES:
            d = torch.zeros((len(ia), 8), dtype=torch.int32, device="cuda"); d[:, 0], d[:, 1] = ia, ib; return engines[m].evaluate(P, d)[0].float().clone()
        x, y = [P[i][..., :3].permute(0, 3, 1, 2).float().div_(255).contiguous(memory_format=torch.channels_last) for i in (ia, ib)]
        with torch.autocast("cuda", dtype=torch.float16): return nets[m](x, y)[0].float()
    def run(group):
        """One chunk of every lane in the group (same frame size): labels, previous-frame logits and last-kept chains, without a host round trip."""
        nonlocal npairs, ndone
        got = []
        for k in group:
            L = lanes[k]; slot, ns, (h, w), last = L.chunks.pop(L.next); L.next += 1; L.done = last; got.append((L, slot, ns))
        G = len(got); S = CH + 2; X = torch.zeros((G, S, h, w, 4), dtype=torch.uint8, device="cuda"); P = X.view(-1, h, w, 4); base = torch.arange(G, device="cuda") * S; gh, gw = -(-h // 16), -(-w // 16)
        ok = np.zeros((G, CH), bool); have = np.zeros((G, CH), bool); M = np.zeros((G, CH, *got[0][0].maps.shape[1:]), np.float32)
        for g, (L, slot, ns) in enumerate(got):
            if not ns: continue
            planes = slot.tensor()[slot.count - slot.fresh:].cuda(non_blocking=True).view(-1); lay = Layout.make(slot.height, slot.width, "yuv420p10le" if slot.bits > 8 else "yuv420p")
            planes_to_pool(planes, lay, len(ns), X[g], 1, slot.colorspace, slot.range == 2)      # the same pixels as PyAV's rgb24 and to_work_u8
            if L.prev is not None: X[g, 0] = L.prev[1]
            for i, n in enumerate(ns):
                have[g, i] = True; ok[g, i] = (ns[i - 1] if i else (L.prev[0] if L.prev else -9)) == n - 1 and n in L.pos
                if ok[g, i]:
                    m = L.maps[L.pos[n]]
                    if m.shape != M.shape[2:]: raise ValueError("label grids differ within a group")
                    M[g, i] = m
        M = torch.from_numpy(M).cuda(); M = M if M.shape[2:] == (gh, gw) else torch.stack([to_grid(z, gh, gw) for z in M.flatten(0, 1)]).view(G, CH, gh, gw)
        okt = torch.from_numpy(ok).cuda(); R = torch.zeros_like(M)
        for g in range(G):                                          # luma differences of one lane at a time keep the memory small
            x = X[g, :CH + 1].float(); R[g] = encode_rms_batch(0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2], gh, gw)
        chg = (M > T_HI) & okt[:, :, None, None]; dil = F.max_pool2d(chg.flatten(0, 1)[:, None].float(), 3, 1, 1)[:, 0].view_as(M) > 0
        D = torch.cat([torch.stack([L.hist if L.hist is not None else torch.zeros((PEND_AGE, gh, gw), dtype=torch.bool, device="cuda") for L, _, _ in got]), dil], 1)
        alive = np.concatenate([np.ones((G, PEND_AGE), bool), ok], 1); recent = torch.zeros_like(chg)
        for j in range(1, PEND_AGE + 1):                             # change j pairs ago, unless the sequence was interrupted since
            link = np.stack([alive[:, PEND_AGE - q:PEND_AGE + CH - q] for q in range(0, j)]).all(0); recent |= D[:, PEND_AGE - j:PEND_AGE + CH - j] & torch.from_numpy(link).cuda()[:, :, None, None]
        E = torch.where(chg & (R < SHOWN_FRAC * M.clamp(max=8.0)), U_VALUE, M); E = torch.where(recent & ~chg & (R >= ARRIVE_MIN), E.clamp_min(U_VALUE), E)
        st, ms = E.flatten(2).amax(2), M.flatten(2).amax(2); gi, ti = np.nonzero(ok); gi, ti = torch.from_numpy(gi).cuda(), torch.from_numpy(ti).cuda(); res = {}
        for m in nets:
            lo = torch.zeros((G, CH), device="cuda"); twin = next((q for q in res if models[q].split("@")[0] == models[m].split("@")[0]), None)
            if twin: lo = res[twin][0] + (okt * (offs[m] - offs[twin]))          # same weights, other offset: only the last-kept chain has to be computed again
            for j in range(0, 0 if twin else len(gi), 16 if m not in engines else 64): z = slice(j, j + (16 if m not in engines else 64)); q, i = gi[z], ti[z]; lo[q, i] = net(m, P, q * S + i, q * S + i + 1)
            ch = torch.zeros((G, CH), device="cuda"); ref = base.clone()                # slot of the last kept frame of every lane
            for g, (L, _, _) in enumerate(got):
                if L.ref: X[g, CH + 1] = L.ref[m]; ref[g] += CH + 1
            for i in range(CH):
                if not have[:, i].any(): break
                cur = base + i + 1; lg = net(m, P, ref, cur); ch[:, i] = lg; o = okt[:, i]
                take = torch.where(o, lg > 0, torch.from_numpy(have[:, i]).cuda()); ref = torch.where(take, cur, ref)   # an interruption restarts the chain at this frame
            res[m] = (lo, ch, P[ref])
        for g, (L, slot, ns) in enumerate(got):
            if ns:
                i = torch.from_numpy(np.flatnonzero(ok[g])).cuda(); L.out["n"] += [n for n, o in zip(ns, ok[g]) if o]; L.out["st"].append(st[g, i]); L.out["master"].append(ms[g, i]); npairs += len(i)
                for m in nets: L.out["logit " + m].append(res[m][0][g, i]); L.out["chain " + m].append(res[m][1][g, i])
                t = len(ns); L.prev = (ns[-1], X[g, t].clone()); L.ref = {m: res[m][2][g].clone() for m in nets}
                h_ = D[g, t:t + PEND_AGE].clone(); brk = np.flatnonzero(~ok[g, :t])
                if len(brk): h_[:max(0, brk[-1] + 1 + PEND_AGE - t)] = False
                L.hist = h_
            if L.done and not getattr(L, "bad", False):               # a file that could not be decoded to the end leaves no scores
                f = lambda s: torch.cat(L.out[s]).cpu().numpy().astype(np.float32) if L.out[s] else np.zeros(0, np.float32)
                for m, o in outs.items(): np.savez(o / L.name, n=np.array(L.out["n"]), strength=f("st"), master=f("master"), logit=f("logit " + m), chain=f("chain " + m))
        torch.cuda.synchronize()
        for k, (L, slot, ns) in zip(group, got):
            slot.release()
            if L.done: del lanes[k]; ndone += 1
    tp = time.time(); held = False; tw = defaultdict(float); failed = []
    while todo or lanes:
        while todo and len(lanes) < a.lanes:
            k = todo.pop(); lanes[k] = L = Lane(items[k]); _, enc, t0, first, last, _ = items[k]; fps = Info(enc).fps; L.shape = (540, 960); L.got = 0
            ld.submit(Job(enc, first, last - first + 1, int(round(t0 * fps)) if t0 is not None else 0, seg=k))
        for c in ld.poll(64, timeout=0.002):                          # chunks stay in the pinned arena until their lane needs them
            L = lanes[c.tag.seg]
            if c.err: print("decode fail", c.tag.path, ERRORS.get(c.err), flush=True); L.bad = True; failed.append(L.name)
            if c.count: L.shape = work_size(c.height, c.width)
            L.chunks[L.got] = (c, list(range(c.n0 + c.count - c.fresh, c.n0 + c.count)) if c.count else [], L.shape, bool(c.last)); L.got += 1
        by = defaultdict(list)
        for k, L in lanes.items():
            if L.next in L.chunks: by[(L.chunks[L.next][2], L.maps.shape[1:])].append(k)
        if not by:
            continue
        t1 = time.time()
        if not held: sl.acquire(); held = True
        t2 = time.time(); run(max(by.values(), key=len)[:a.group]); tw['lock'] += t2 - t1; tw['run'] += time.time() - t2
        if sl.expired(): sl.release(); held = False
        if time.time() - tp > 15: tp = time.time(); print(f"{ndone}/{len(items)} encodes, {npairs} pairs, {npairs / (tp - t00):.0f} pairs/s, seconds in lock {tw['lock']:.0f} run {tw['run']:.0f} of {tp - t00:.0f}, lanes ready {sum(map(len, by.values()))}/{len(lanes)}", flush=True)
    if held: sl.release()
    print(f"done {ndone} encodes, {npairs} pairs in {time.time() - t00:.0f}s" + (f", {len(set(failed))} FAILED: {sorted(set(failed))}" if failed else ""), flush=True); os._exit(bool(failed))
if __name__ == "__main__": main()
