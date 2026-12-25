"""Benchmark table from score files.

usage: report.py <test tag> [--tune <val tag>] [--model_tag name:tag ...]
For every method: share of real changes kept (keep) and of duplicates detected (dup) per tier, at the method's
default threshold and, with --tune, at the single threshold that maximises min(keep, dup) on the validation scores.
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.baselines import BASELINES
from dedup.labels import T_LO, T_HI
from dedup.tiers import TIER, ENC2TIER
from dedup.data import load_strength

_SC = {}
def strength_of(vid, seg, n):
    key = (vid, seg)
    if key not in _SC:
        idx, m = load_strength(Path('data/seg') / vid / seg); _SC[key] = dict(zip(idx.tolist(), np.asarray(m, dtype=np.float32).reshape(len(idx), -1).max(1)))
    d = _SC[key]; return np.array([d[int(x)] for x in n], np.float32)

def load(tags):
    """tags: comma-separated score tags; files with the same name are merged (same pairs required)."""
    tags = tags.split(","); D = {}
    for f in sorted(glob.glob(f"data/scores/{tags[0]}/*.npz")):
        vid, seg, enc = Path(f).stem.split(".", 2); t = ENC2TIER.get(enc)
        if t is None or (EX and Path(f).name.startswith(EX)): continue
        z = dict(np.load(f)); ok = True
        for other in tags[1:]:
            g = Path(f"data/scores/{other}") / Path(f).name
            if not g.exists(): ok = False; break
            y = np.load(g)
            if len(y["n"]) != len(z["n"]) or (y["n"] != z["n"]).any(): ok = False; break
            for k in y.files:
                if k not in z: z[k] = y[k]
        if not ok: continue
        for k, v in z.items():
            if k in ("n", "master"): continue
            D.setdefault(t, {}).setdefault(k, []).append(v)
    return {t: {k: np.concatenate(v) for k, v in d.items()} for t, d in D.items()}

def is_dup(name, score, thr=None):
    if name in ("logit", "chain"): return score <= (0.0 if thr is None else thr)
    fn, d, direction = BASELINES[name]; thr = d if thr is None else thr
    return score <= thr if direction == "le" else score >= thr

def kd(dupmask, s):
    chg, dup = s > T_HI, s < T_LO
    return (float((~dupmask[chg]).mean()) if chg.any() else float("nan"), float(dupmask[dup].mean()) if dup.any() else float("nan"))

def tune(name, D):
    sc = np.concatenate([D[t][name] for t in D if name in D[t]]); s = np.concatenate([D[t]["strength"] for t in D if name in D[t]])
    m = (s > T_HI) | (s < T_LO); sc, s = sc[m], s[m]
    cand = np.unique(np.quantile(sc, np.linspace(0, 1, 801)))
    best = (-1, None)
    for c in cand:
        k, d = kd(is_dup(name, sc, c), s)
        if min(k, d) > best[0]: best = (min(k, d), float(c))
    return best[1]

ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--tune", default=""); ap.add_argument("--json", default=""); ap.add_argument("--exclude", default="", help="json file whose \"score\" list names segments to leave out, e.g. data/v3/meta/exclude.json")
a = ap.parse_args(); EX = tuple(json.load(open(a.exclude))["score"]) if a.exclude else ()
T = load(a.tag); V = load(a.tune) if a.tune else None
tiers = [t for t in TIER if t in T]
names = sorted({k for t in T for k in T[t] if k not in ("strength", "master")}, key=lambda k: (k not in ("logit", "chain"), k))
print("pairs per tier:", {t: (int((T[t]["strength"] > T_HI).sum()), int((T[t]["strength"] < T_LO).sum()), int(((T[t]["strength"] >= T_LO) & (T[t]["strength"] <= T_HI)).sum())) for t in tiers}, "(changed, duplicate, undecided)")
rows = []
for mode in (["default"] + (["tuned"] if V else [])):
    print(f"\n== {mode} threshold ==   keep% / dup% per tier, worst = min over high/medium/low")
    print(f"{'method':24s}" + "".join(f"{t:>16s}" for t in tiers) + f"{'worst':>8s}  thr")
    for n in names:
        thr = None
        if mode == "tuned":
            if n not in next(iter(V.values())): continue
            thr = tune(n, V)
        cells = []; worst = 1.0
        for t in tiers:
            if n not in T[t]: cells.append("       -       "); continue
            k, d = kd(is_dup(n, T[t][n], thr), T[t]["strength"]); cells.append(f"{100 * k:6.2f} /{100 * d:6.2f}")
            if t != "verylow": worst = min(worst, k, d)
            rows.append(dict(method=n, mode=mode, tier=t, keep=k, dup=d, thr=thr))
        label = "DedupNet (ours)" if n == "logit" else "DedupNet, last-kept ref" if n == "chain" else n
        print(f"{label:24s}" + "".join(f"{c:>16s}" for c in cells) + f"{100 * worst:8.2f}  {'' if thr is None else f'{thr:.4g}'}")
if a.json: json.dump(rows, open(a.json, "w"))
