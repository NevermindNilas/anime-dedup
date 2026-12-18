"""List and visualise model errors from a score tag.

usage: errors.py <tag> [--show N] [--out png] [--kind miss|false] [--tier t]
miss  = real change predicted duplicate (frame would be dropped); false = duplicate predicted changed.
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.labels import T_LO, T_HI, effective
from dedup.tiers import ENC2TIER
from dedup.data import load_cells, load_strength, encodes_of
from dedup.evaluate import native_frames
from dedup.video import to_work_u8
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--show", type=int, default=0); ap.add_argument("--out", default="errors.png")
ap.add_argument("--kind", default="miss"); ap.add_argument("--tier", default=""); ap.add_argument("--gain", type=float, default=12); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--smin", type=float, default=0); ap.add_argument("--smax", type=float, default=1e9)
a = ap.parse_args()
rows = []; tot = {}
for f in sorted(glob.glob(f"data/scores/{a.tag}/*.npz")):
    vid, seg, enc = Path(f).stem.split(".", 2); z = np.load(f); t = ENC2TIER.get(enc, "?")
    idx_, m_ = load_strength(Path('data/seg') / vid / seg); d_ = dict(zip(idx_.tolist(), np.asarray(m_, dtype=np.float32).reshape(len(idx_), -1).max(1)))
    s, lg = np.array([d_[int(x)] for x in z["n"]], np.float32), z["logit"]
    c = tot.setdefault(t, np.zeros(4, int)); c += [int((s > T_HI).sum()), int(((s > T_HI) & (lg <= 0)).sum()), int((s < T_LO).sum()), int(((s < T_LO) & (lg > 0)).sum())]
    for n, si, li in zip(z["n"], s, lg):
        if si > T_HI and li <= 0: rows.append(("miss", t, vid, seg, enc, int(n), float(si), float(li)))
        if si < T_LO and li > 0: rows.append(("false", t, vid, seg, enc, int(n), float(si), float(li)))
for t, c in tot.items(): print(f"{t:8s} changed {c[0]:7d} missed {c[1]:5d} ({100 * c[1] / max(c[0], 1):.2f}%)   dup {c[2]:7d} false {c[3]:5d} ({100 * c[3] / max(c[2], 1):.2f}%)")
import collections
for kind in ("miss", "false"):
    r = [x for x in rows if x[0] == kind]
    if kind == "miss":
        st = np.array([x[6] for x in r]); print("missed changes by strength:", {f"{lo}-{hi}": int(((st >= lo) & (st < hi)).sum()) for lo, hi in ((2.5, 4), (4, 6), (6, 10), (10, 20), (20, 1e9))})
    else:
        st = np.array([x[6] for x in r]); print("false changes by dup strength:", {f"{lo}-{hi}": int(((st >= lo) & (st < hi)).sum()) for lo, hi in ((0, .1), (.1, .25), (.25, .5), (.5, .75))})
    print(kind, "by video:", collections.Counter(x[2] for x in r).most_common(8))
if a.show:
    r = [x for x in rows if x[0] == a.kind and (not a.tier or x[1] == a.tier) and a.smin <= x[6] < a.smax]
    rng = np.random.default_rng(a.seed); pick = [r[i] for i in rng.choice(len(r), min(a.show, len(r)), replace=False)]
    out = []
    for kind, t, vid, seg, enc, n, si, li in pick:
        sd = Path("data/seg") / vid / seg; encs, t0 = encodes_of(sd); idx, cells = load_cells(sd)
        fr = {m: to_work_u8(x) for m, x in native_frames(sd / f"{enc}.mkv", t0 if enc.startswith("re_") else None, n - 1, n)}
        A, B = fr[n - 1].astype(np.float32), fr[n].astype(np.float32); H, W = A.shape[:2]
        idx, cells = load_strength(sd); E = np.asarray(cells[int(np.where(idx == n)[0][0])], dtype=np.float32); E = cv2.resize(E, (W, H), interpolation=cv2.INTER_NEAREST)
        cy, cx = np.unravel_index(E.argmax(), E.shape); S = 96
        if kind == "false":
            d0 = np.abs(B - A).mean(2); d0 = cv2.blur(d0, (32, 32)); cy, cx = np.unravel_index(d0.argmax(), d0.shape)
        y0 = int(np.clip(cy - S, 0, H - 2 * S)); x0 = int(np.clip(cx - S, 0, W - 2 * S)); d = (B - A).mean(2)
        Z = 2; rs = lambda im: cv2.resize(im, None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST)
        tl = [rs(A[y0:y0 + 2 * S, x0:x0 + 2 * S].astype(np.uint8)), rs(B[y0:y0 + 2 * S, x0:x0 + 2 * S].astype(np.uint8)),
              cv2.cvtColor(rs(np.clip(128 + d[y0:y0 + 2 * S, x0:x0 + 2 * S] * a.gain, 0, 255).astype(np.uint8)), cv2.COLOR_GRAY2RGB)]
        th = cv2.resize(B.astype(np.uint8), (int(W * S * Z / H), S * Z)); sc = th.shape[0] / H
        cv2.rectangle(th, (int(x0 * sc), int(y0 * sc)), (int((x0 + 2 * S) * sc), int((y0 + 2 * S) * sc)), (255, 255, 0), 1)
        dth = cv2.cvtColor(cv2.resize(np.clip(128 + d * a.gain, 0, 255).astype(np.uint8), (th.shape[1], S * Z)), cv2.COLOR_GRAY2RGB)
        row = np.concatenate([np.pad(x, ((0, 0), (0, 4), (0, 0))) for x in tl + [np.concatenate([th, dth], 0)]], 1)
        cv2.putText(row, f"{kind} {t} {vid}/{seg}/{enc} n={n} strength={si:.2f} logit={li:.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        out.append(row)
    w = max(o.shape[1] for o in out)
    cv2.imwrite(a.out, cv2.cvtColor(np.concatenate([np.pad(o, ((0, 0), (0, w - o.shape[1]), (0, 0))) for o in out], 0), cv2.COLOR_RGB2BGR))
