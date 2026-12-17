"""Exploration: per-pair diff statistics across independent encodes of the same video."""
import sys, av, numpy as np, json
from pathlib import Path

def ydec(path, n):
    c = av.open(str(path)); s = c.streams.video[0]; s.thread_type = "AUTO"
    out = []
    for f in c.decode(s):
        out.append((f.pts * float(s.time_base), f.to_ndarray(format="gray")))  # full-range gray conversion
        if len(out) >= n: break
    c.close(); return out

def bpool(x, k):
    h, w = x.shape; return x[:h//k*k, :w//k*k].reshape(h//k, k, w//k, k).mean((1, 3))

d = Path(sys.argv[1]); names = sys.argv[2].split(","); n = int(sys.argv[3])
seqs = {nm: ydec(next(d.glob(nm + ".*")), n) for nm in names}
for nm, s in seqs.items(): print(nm, len(s), s[0][0], s[1][0], s[-1][0], s[0][1].shape)
N = min(len(s) for s in seqs.values())
rows = []
prev = {nm: seqs[nm][0][1].astype(np.int16) for nm in names}
for i in range(1, N):
    cur = {nm: seqs[nm][i][1].astype(np.int16) for nm in names}
    dd = {nm: (cur[nm] - prev[nm]).astype(np.float32) for nm in names}
    r = {"i": i}
    maps = []
    for nm in names:
        m = bpool(np.abs(dd[nm]), 24); maps.append(m)
        r["bmax_" + nm] = float(m.max()); r["mean_" + nm] = float(np.abs(dd[nm]).mean())
        r["lf_" + nm] = float(np.abs(bpool(dd[nm], 120)).max())
    r["cmin"] = float(np.min(maps, 0).max()); r["cmed"] = float(np.median(maps, 0).max())
    cp = 0
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            cp = cp + bpool(dd[names[a]] * dd[names[b]], 24)
    cp /= len(names) * (len(names) - 1) / 2
    r["xrms"] = float(np.sqrt(max(cp.max(), 0)))
    dm = np.mean([dd[nm] for nm in names], 0)
    r["mbmax"] = float(bpool(np.abs(dm), 24).max()); r["mlf"] = float(np.abs(bpool(dm, 120)).max())
    rows.append(r); prev = cur
json.dump(rows, open(sys.argv[4], "w"))
import pandas as pd
df = pd.DataFrame(rows)
print(df.describe(percentiles=[.05, .25, .5, .75, .95]).T.to_string())
for col in ["bmax_" + names[0], "cmin", "xrms", "mbmax"]:
    h, e = np.histogram(np.log10(df[col] + 1e-3), bins=24, range=(-3, 2.2))
    print(col, " ".join(f"{x}" for x in h))
