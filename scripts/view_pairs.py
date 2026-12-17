"""Montage of chosen pairs of a segment using the mean over all >=720p encodes (denoised view).
usage: view_pairs.py <seg dir> <n1,n2,...> <out.png> [gain]
row: A crop | B crop | diff x gain (crop around strongest cell) | whole-frame diff thumbnail
"""
import sys, json
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.video import iter_frames, to_work_u8
from dedup.labels import effective, cell_maps
seg = Path(sys.argv[1]); ns = [int(x) for x in sys.argv[2].split(",")]; out = sys.argv[3]; gain = float(sys.argv[4]) if len(sys.argv) > 4 else 16
z = np.load(seg / "consensus.npz"); idx = z["idx"]; cm = cell_maps(z).astype(np.float32); E = effective(cm)
need = set(ns) | {n - 1 for n in ns}; acc = {}
for enc in z["encodes"]:
    for n, a in iter_frames(seg / f"{enc}.mkv", min(need), max(need) + 1, float(z["fps"])):
        if n in need: acc[n] = acc.get(n, 0) + to_work_u8(a).astype(np.float32) / len(z["encodes"])
rows = []
for n in ns:
    k = int(np.where(idx == n)[0][0]); e = E[k]; cy, cx = np.unravel_index(e.argmax(), e.shape)
    A, B = acc[n - 1], acc[n]; H, W = A.shape[:2]; S = 96
    y0 = int(np.clip(cy * 16 + 8 - S, 0, H - 2 * S)); x0 = int(np.clip(cx * 16 + 8 - S, 0, W - 2 * S))
    d = (B - A).mean(2)
    Z = 2
    t = [cv2.resize(A[y0:y0 + 2 * S, x0:x0 + 2 * S].astype(np.uint8), None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST),
         cv2.resize(B[y0:y0 + 2 * S, x0:x0 + 2 * S].astype(np.uint8), None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST),
         cv2.cvtColor(cv2.resize(np.clip(128 + d[y0:y0 + 2 * S, x0:x0 + 2 * S] * gain, 0, 255).astype(np.uint8), None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2RGB),
         cv2.cvtColor(cv2.resize(np.clip(128 + d * gain, 0, 255).astype(np.uint8), (int(W * 2 * S * Z / H) // 2, S * Z)), cv2.COLOR_GRAY2RGB)]
    th = cv2.resize(B.astype(np.uint8), (t[3].shape[1], S * Z)); cv2.rectangle(th, (int(x0 * th.shape[1] / W), int(y0 * th.shape[0] / H)), (int((x0 + 2 * S) * th.shape[1] / W), int((y0 + 2 * S) * th.shape[0] / H)), (255, 255, 0), 1)
    t[3] = np.concatenate([t[3], th], 0)
    row = np.concatenate([np.pad(x, ((0, 0), (0, 4), (0, 0))) for x in t], 1)
    cv2.putText(row, f"n={n} eff={e.max():.2f} loc={cm[k,0].max():.2f} lf={cm[k,1].max():.2f} chr={cm[k,2].max():.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    rows.append(row)
cv2.imwrite(out, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
