"""Consensus statistics for every frame pair of a segment.

usage: label.py <seg dir> [more seg dirs...]
Decodes all >=720p encodes of the segment, aligned by frame index, and writes <seg dir>/consensus.npz
"""
import sys, json, itertools
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.video import iter_frames, frame_to_tensor, to_work_u8, luma
from dedup.consensus import pair_stats
import av

torch.set_num_threads(4)

def probe(path):
    c = av.open(str(path)); s = c.streams.video[0]
    r = (s.codec_context.height, s.codec_context.width, float(s.average_rate or s.guessed_rate)); c.close(); return r

def run(seg: Path):
    out = seg / "consensus.npz"
    if out.exists(): return "skip"
    meta = json.load(open(seg.parent / "meta.json")); k = int(seg.name[1:]); t0, t1 = meta["segments"][k]
    files = sorted(seg.glob("*.mkv"))
    info = {f.stem: probe(f) for f in files}
    use = [f for f in files if info[f.stem][0] >= 720]
    if len(use) < 2: return f"too few encodes ({len(use)})"
    fps = info[use[0].stem][2]
    n0, n1 = int(round(t0 * fps)), int(round(t1 * fps))
    its = [iter_frames(f, n0, n1, fps, threads=2) for f in use]
    prev = None; rows = []; idx = []
    for tup in zip(*its):
        ns = {n for n, _ in tup}
        if len(ns) != 1: return f"misaligned {sorted(ns)}"
        w = torch.cat([frame_to_tensor(to_work_u8(a)) for _, a in tup])        # (E,3,h,w)
        y = luma(w); cbcr = torch.cat([w[:, 2:3] - y, w[:, 0:1] - y], 1) * 0.5
        if prev is not None and tup[0][0] == prev[2] + 1:
            st = pair_stats(y - prev[0], cbcr - prev[1]); rows.append(st); idx.append(tup[0][0])
        prev = (y, cbcr, tup[0][0])
    if len(rows) < 10: return f"short ({len(rows)})"
    tmp = seg / "consensus.tmp.npz"
    np.savez_compressed(tmp, idx=np.array(idx), encodes=np.array([f.stem for f in use]), fps=fps,
                        c8=torch.stack([r["c8"] for r in rows]).numpy().astype(np.float32),
                        p8=torch.stack([r["p8"] for r in rows]).numpy().astype(np.float16),
                        lf=torch.stack([r["lf"] for r in rows]).numpy().astype(np.float32),
                        cc16=torch.stack([r["cc16"] for r in rows]).numpy().astype(np.float32),
                        mean_abs=torch.stack([r["mean_abs"] for r in rows]).numpy(),
                        bmax16=torch.stack([r["bmax16"] for r in rows]).numpy(),
                        tot_pow=torch.stack([r["tot_pow"] for r in rows]).numpy())
    tmp.rename(out)
    return f"ok pairs={len(rows)} encodes={len(use)}"

for a in sys.argv[1:]:
    try: print(a, run(Path(a)), flush=True)
    except Exception as e: print(a, "ERROR", repr(e)[:300], flush=True)
