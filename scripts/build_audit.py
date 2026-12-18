"""Blind audit sheets: frame pairs from the test set rendered without labels, plus a hidden key.
usage: build_audit.py <score tag> <out dir>"""
import glob, json, random, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.labels import T_LO, T_HI
from dedup.tiers import ENC2TIER
from dedup.data import load_strength, encodes_of
from dedup.evaluate import native_frames
from dedup.video import to_work_u8
tag, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
rng = random.Random(11); pool = {k: [] for k in ("dup", "subtle", "clear", "miss", "false", "undecided")}
for f in sorted(glob.glob(f"data/scores/{tag}/*.npz")):
    vid, seg, enc = Path(f).stem.split(".", 2); t = ENC2TIER.get(enc); z = np.load(f)
    for n, s, lg in zip(z["n"], z["strength"], z["logit"]):
        it = (vid, seg, enc, int(n), float(s), float(lg), t)
        if s < T_LO: pool["false" if lg > 0 else "dup"].append(it)
        elif s > T_HI: pool["miss" if lg <= 0 else ("subtle" if s < 6 else "clear")].append(it)
        else: pool["undecided"].append(it)
want = dict(dup=44, subtle=40, clear=16, miss=36, false=36, undecided=28)
items = []
for k, n in want.items():
    # spread over tiers and videos
    rng.shuffle(pool[k]); seen = {}; pick = []
    for it in pool[k]:
        key = (it[0], it[6])
        if seen.get(key, 0) >= 2: continue
        seen[key] = seen.get(key, 0) + 1; pick.append(it)
        if len(pick) >= n: break
    items += [(k,) + it for it in pick]
rng.shuffle(items)
key = {}; rows = []
def crop_row(A, B, cy, cx, S=72, Z=2, gain=8):
    H, W = A.shape[:2]; y0 = int(np.clip(cy - S, 0, H - 2 * S)); x0 = int(np.clip(cx - S, 0, W - 2 * S)); d = (B - A).mean(2)
    rs = lambda im: cv2.resize(im, None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST)
    return [rs(A[y0:y0 + 2 * S, x0:x0 + 2 * S].astype(np.uint8)), rs(B[y0:y0 + 2 * S, x0:x0 + 2 * S].astype(np.uint8)),
            cv2.cvtColor(rs(np.clip(128 + d[y0:y0 + 2 * S, x0:x0 + 2 * S] * gain, 0, 255).astype(np.uint8)), cv2.COLOR_GRAY2RGB)], (x0, y0, 2 * S)
for qi, (kind, vid, seg, enc, n, s, lg, tier) in enumerate(items):
    qid = f"Q{qi + 1:03d}"; sd = Path("data/seg") / vid / seg; _, t0 = encodes_of(sd); idx, M = load_strength(sd)
    fr = {m: to_work_u8(x).astype(np.float32) for m, x in native_frames(sd / f"{enc}.mkv", t0 if enc.startswith("re_") else None, n - 1, n)}
    A, B = fr[n - 1], fr[n]; H, W = A.shape[:2]
    e = cv2.blur(np.abs(B - A).mean(2), (24, 24)); cy1, cx1 = np.unravel_index(e.argmax(), e.shape)
    m = cv2.resize(np.asarray(M[int(np.where(idx == n)[0][0])], dtype=np.float32), (W, H), interpolation=cv2.INTER_NEAREST); cy2, cx2 = np.unravel_index(m.argmax(), m.shape)
    (t1, b1), (t2, b2) = crop_row(A, B, cy1, cx1), crop_row(A, B, cy2, cx2)
    th = cv2.resize(B.astype(np.uint8), (int(W * 288 / H), 288)); sc = 288 / H
    for (x0, y0, sz), col in ((b1, (255, 255, 0)), (b2, (0, 255, 255))): cv2.rectangle(th, (int(x0 * sc), int(y0 * sc)), (int((x0 + sz) * sc), int((y0 + sz) * sc)), col, 2)
    row = np.concatenate([np.pad(x, ((0, 0), (0, 3), (0, 0))) for x in t1] + [np.zeros((288, 10, 3), np.uint8)] + [np.pad(x, ((0, 0), (0, 3), (0, 0))) for x in t2] + [np.zeros((288, 10, 3), np.uint8), th], 1)
    cv2.rectangle(row, (0, 0), (64, 20), (0, 0, 0), -1); cv2.putText(row, qid, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    rows.append(row); key[qid] = dict(kind=kind, vid=vid, seg=seg, enc=enc, n=n, strength=s, logit=lg, tier=tier)
PER = 4
for si in range(0, len(rows), PER):
    grp = rows[si:si + PER]; w = max(r.shape[1] for r in grp)
    im = np.concatenate([np.pad(r, ((0, 2), (0, w - r.shape[1]), (0, 0))) for r in grp], 0)
    cv2.imwrite(str(out / f"sheet_{si // PER + 1:02d}.png"), cv2.cvtColor(cv2.resize(im, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
json.dump(key, open(out.parent / (out.name + "_key.json"), "w"), indent=0)
print(len(rows), "items", {k: sum(1 for v in key.values() if v["kind"] == k) for k in want}, "sheets", (len(rows) + PER - 1) // PER)
