"""Share of pairs called 'changed' per true-change strength bin, for the model and block-style baselines.
usage: by_strength.py <model tag> <baseline tag> [block threshold]"""
import glob, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.tiers import ENC2TIER
mt, bt = sys.argv[1], sys.argv[2]; bthr = float(sys.argv[3]) if len(sys.argv) > 3 else 2.456
rows = {}
for f in sorted(glob.glob(f"data/scores/{bt}/*.npz")):
    g = Path(f"data/scores/{mt}") / Path(f).name
    if not g.exists(): continue
    z, y = np.load(f), np.load(g); t = ENC2TIER.get(Path(f).stem.split(".", 2)[2])
    if len(z["n"]) != len(y["n"]): continue
    r = rows.setdefault(t, dict(s=[], block=[], vd=[], lg=[]))
    r["s"].append(y["strength"]); r["block"].append(z["tas_block"]); r["vd"].append(z["vdecimate_pct"]); r["lg"].append(y["logit"])
bins = [(0, .1), (.1, .2), (.2, .35), (2.5, 4), (4, 6), (6, 10), (10, 30), (30, 1e9)]
print("% called CHANGED          " + "".join(f"{lo}-{hi if hi < 1e8 else 'inf'}".rjust(10) for lo, hi in bins))
allr = {k: np.concatenate([np.concatenate(rows[t][k]) for t in rows]) for k in ("s", "block", "vd", "lg")}
print("pairs (all tiers)         " + "".join(f"{int(((allr['s'] >= lo) & (allr['s'] < hi)).sum()):10d}" for lo, hi in bins))
for t in ("clean", "high", "medium", "low", "verylow"):
    r = {k: np.concatenate(v) for k, v in rows[t].items()}
    for name, pred in (("DedupNet", r["lg"] > 0), ("block 5.0 (default)", r["block"] > 5), (f"block {bthr} (tuned)", r["block"] > bthr), ("vdecimate 1.1", r["vd"] > 1.1)):
        print(f"{t[:6]:7s}{name:19s}" + "".join(f"{100 * pred[(r['s'] >= lo) & (r['s'] < hi)].mean():10.1f}" if ((r['s'] >= lo) & (r['s'] < hi)).any() else "         -" for lo, hi in bins))
