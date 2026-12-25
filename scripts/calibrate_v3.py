"""Choose the calibration offset of a v3 checkpoint on the validation splits only.

usage: calibrate_v3.py <candidates> --new <tag in data/scores>:<tag in data/v3/scores> [--ref ref_val:ref_val2]

Every candidate <c> needs its own scores <tag>_<c> from score_fast.py (--models c1=final.pt@-1.0,c2=final.pt@-1.5,...): in last-kept
mode the offset decides which frame is the next reference, so shifting stored scores is wrong there.
Rule: the candidate whose smallest margin over v2 on the 20 axes (5 tiers, 2 modes, dropped changes and missed duplicates) is largest;
margin = (errors of v2 - errors of v3) / sqrt(their sum + 1). Where v2 has no errors the best margin is 0, so ties are decided by the smallest
margin on the axes where v2 has at least 5 errors, then by the sum. Shows that are also in training under another title are left out.
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from dedup.labels import T_HI, T_LO
from dedup.tiers import ENC2TIER, TIER
ap = argparse.ArgumentParser(); ap.add_argument("cands"); ap.add_argument("--new", required=True); ap.add_argument("--ref", default="ref_val:ref_val2"); ap.add_argument("--allow_missing", action="store_true"); a = ap.parse_args()
cands = a.cands.split(","); EX = tuple(json.load(open(ROOT / "data/v3/meta/exclude.json"))["score"]); E = {}
load = lambda d: {os.path.basename(f): dict(np.load(f)) for f in glob.glob(f"{d}/*.npz")}
for base, ref, new in zip((ROOT / "data/scores", ROOT / "data/v3/scores"), a.ref.split(":"), a.new.split(":")):
    D = {m: load(base / f"{ref}_{m}") for m in ("v2", "v1")} | {c: load(base / f"{new}_{c}") for c in cands}
    short = {m: len(set(D["v2"]) ^ set(d)) for m, d in D.items() if set(d) != set(D["v2"])}
    if (short or not D["v2"]) and not a.allow_missing: sys.exit(f"incomplete scores in {base}: files that differ from the v2 set {short or 'no v2 scores'}")
    F = set.intersection(*[set(d) for d in D.values()]); G = {f for f in F if not f.startswith(EX)}
    print(base.relative_to(ROOT), "encodes per model", {m: len(d) for m, d in D.items()}, "used", len(G))
    for f in G:
        t = ENC2TIER.get(f[:-4].split(".", 2)[2])
        if not t: continue
        s = D["v2"][f]["strength"]; hi, lo = s > T_HI, s < T_LO
        for m in D:
            z = D[m][f]; assert (z["n"] == D["v2"][f]["n"]).all()
            for k in ("logit", "chain"):
                e = E.setdefault((m, k, t), np.zeros(4, int)); e += (int((z[k][hi] <= 0).sum()), int((z[k][lo] > 0).sum()), int(hi.sum()), int(lo.sum()))
T = [t for t in TIER if ("v2", "logit", t) in E]; print("changed / duplicate pairs", {t: tuple(E[("v2", "logit", t)][2:].tolist()) for t in T}); best = {}
for m in ["v2", "v1"] + cands:
    line = f"{m:5s} " + " | ".join(n + " " + " ".join("{:4d}/{:<3d}".format(*E[(m, k, t)][:2]) for t in T) for k, n in (("logit", "previous"), ("chain", "last kept")))
    for r in ("v2", "v1") if m in cands else ():
        g = [(E[(r, k, t)][i] - E[(m, k, t)][i]) / (E[(r, k, t)][i] + E[(m, k, t)][i] + 1) ** 0.5 for k in ("logit", "chain") for t in T for i in (0, 1)]
        line += f"  vs {r}: {sum(x >= 0 for x in g)}/{len(g)} not worse, smallest margin {min(g):+.2f}"
        if r == "v2": best[m] = (min(g), min(x for x, q in zip(g, [E[(r, k, t)][i] for k in ("logit", "chain") for t in T for i in (0, 1)]) if q >= 5), sum(g))
    print(line)
print("chosen:", max(best, key=best.get))
