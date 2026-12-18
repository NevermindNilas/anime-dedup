"""Run DedupNet and the TAS block detector over a video in pipeline mode (reference = last kept frame).
usage: run_clip.py <video> [weights] [out.npz]"""
import sys, time, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.infer import AnimeDedup
from dedup.baselines import tas_block
from dedup.video import iter_frames
from dedup.gpu_gate import Slice
video = sys.argv[1]; w = sys.argv[2] if len(sys.argv) > 2 else "weights/dedupnet_v1.pt"
frames = [(n, torch.from_numpy(a)) for n, a in iter_frames(video, threads=4)]
print(len(frames), "frames", tuple(frames[0][1].shape), flush=True)
sl = Slice(); sl.acquire()
try:
    d = AnimeDedup(w, "cuda"); ours, logits, blk, bscore = [], [], [], []; bref = None
    t = time.perf_counter()
    for n, u8 in frames:
        f = u8.cuda().permute(2, 0, 1)[None]
        x = d.prepare(f)
        if d.ref is None: d.ref = x; ours.append(False); logits.append(9.9)
        else:
            lg = d.logit(d.ref, x); logits.append(lg); dup = lg <= 0; ours.append(dup)
            if not dup: d.ref = x
        ff = f.float()
        if bref is None: bref = ff; blk.append(False); bscore.append(99.0)
        else:
            s = tas_block(bref, ff); bscore.append(s); dup = s <= 5.0; blk.append(dup)
            if not dup: bref = ff
        if sl.expired(): sl.release(); sl.acquire()
    torch.cuda.synchronize()
finally:
    sl.release()
ours, blk = np.array(ours), np.array(blk)
print(f"DedupNet: {ours.sum()} of {len(ours)} frames are duplicates ({100 * ours.mean():.1f}%)   TAS block: {blk.sum()} ({100 * blk.mean():.1f}%)")
print(f"both duplicate {int((ours & blk).sum())}, only DedupNet says duplicate {int((ours & ~blk).sum())}, only block says duplicate {int((~ours & blk).sum())}")
if len(sys.argv) > 3: np.savez(sys.argv[3], n=np.array([n for n, _ in frames]), ours=ours, logit=np.array(logits), block=blk, bscore=np.array(bscore))
