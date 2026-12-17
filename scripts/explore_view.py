"""Montage for given pair indices: crop around max consensus block; rows = pairs; cols = A, B, diff x gain per encode."""
import sys, av, numpy as np, cv2
from pathlib import Path
d = Path(sys.argv[1]); names = sys.argv[2].split(","); idx = [int(x) for x in sys.argv[3].split(",")]; out = sys.argv[4]
gain = float(sys.argv[5]) if len(sys.argv) > 5 else 16
need = set(idx) | {i - 1 for i in idx}; mx = max(need)
fr = {nm: {} for nm in names}
for nm in names:
    c = av.open(str(next(d.glob(nm + ".*")))); s = c.streams.video[0]
    for k, f in enumerate(c.decode(s)):
        if k in need: fr[nm][k] = f.to_ndarray(format="bgr24")
        if k >= mx: break
    c.close()
def bpool(x, k):
    h, w = x.shape; return x[:h//k*k, :w//k*k].reshape(h//k, k, w//k, k).mean((1, 3))
rows = []
for i in idx:
    dd = [cv2.cvtColor(fr[nm][i], cv2.COLOR_BGR2GRAY).astype(np.float32) - cv2.cvtColor(fr[nm][i-1], cv2.COLOR_BGR2GRAY).astype(np.float32) for nm in names]
    m = np.min([bpool(np.abs(x), 24) for x in dd], 0)
    by, bx = np.unravel_index(m.argmax(), m.shape); cy, cx = by*24+12, bx*24+12
    S = 128; y0 = int(np.clip(cy - S, 0, 1080 - 2*S)); x0 = int(np.clip(cx - S, 0, 1920 - 2*S))
    tiles = [fr[names[0]][i-1][y0:y0+2*S, x0:x0+2*S], fr[names[0]][i][y0:y0+2*S, x0:x0+2*S]]
    for x in dd:
        t = np.clip(128 + x[y0:y0+2*S, x0:x0+2*S] * gain, 0, 255).astype(np.uint8); tiles.append(cv2.cvtColor(t, cv2.COLOR_GRAY2BGR))
    # whole-frame mean-diff thumbnail
    dm = np.mean(dd, 0); th = cv2.resize(np.clip(128 + dm * gain, 0, 255).astype(np.uint8), (455, 256), interpolation=cv2.INTER_AREA)
    tiles.append(cv2.cvtColor(th, cv2.COLOR_GRAY2BGR))
    row = np.concatenate([np.pad(t, ((0, 0), (0, 4), (0, 0))) for t in tiles], 1)
    cv2.putText(row, f"{i} cmin={m.max():.2f} @({cx},{cy})", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    rows.append(row)
cv2.imwrite(out, np.concatenate(rows, 0))
