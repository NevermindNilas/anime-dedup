"""Released form of the labels: per segment one npz with the maxima of the strength map and of its three components.

usage: export_labels.py data data/labels --check      compare with the files that exist
       export_labels.py data/v3 data/v3/labels        write <video id>.<segment>.npz
"""
import argparse, sys
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("out"); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
R, O = Path(a.root), Path(a.out); O.mkdir(parents=True, exist_ok=True); n = pairs = 0; worst = 0.0; bad = 0
for seg in sorted(R.glob("seg/*/s*")):
    if not (seg / "consensus.npz").exists() or not (seg / "strength_v3.npy").exists(): continue
    m = lambda x: np.asarray(x, dtype=np.float32).reshape(len(x), -1).max(1).astype(np.float16)
    cells = np.load(seg / "cells.npy", mmap_mode="r"); d = dict(frame=np.load(seg / "consensus.npz")["idx"].astype(np.int32), strength=m(np.load(seg / "strength_v3.npy", mmap_mode="r")), local=m(cells[:, 0]), lowfreq=m(cells[:, 1]), chroma=m(cells[:, 2]))
    if not len({len(v) for v in d.values()}) == 1: print("lengths differ", seg); bad += 1; continue
    f = O / f"{seg.parent.name}.{seg.name}.npz"; n += 1; pairs += len(d["frame"])
    if a.check:
        if not f.exists(): continue
        z = np.load(f); bad += (z["frame"] != d["frame"]).any() if len(z["frame"]) == len(d["frame"]) else 1
        if len(z["frame"]) == len(d["frame"]): worst = max(worst, *(float(np.abs(z[k].astype(np.float32) - d[k].astype(np.float32)).max()) for k in d if k != "frame"))
    else: np.savez_compressed(f, **d)
print(n, "segments", pairs, "pairs", f"| compared with {O}: largest difference {worst}" if a.check else f"written to {O}", "| problems", bad)
