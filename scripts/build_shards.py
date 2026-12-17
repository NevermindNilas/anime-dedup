"""Pre-extract training crops to uint8 shards so training itself never touches the CPU decoder.

usage: build_shards.py <out dir> <n samples> [workers] [seed] [split]
shard_XXXX.npz-like trio: a_XXXX.npy, b_XXXX.npy (N,3,C,C) uint8, e_XXXX.npy (N,C/16,C/16) float16 strengths
"""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torch.utils.data import DataLoader
from dedup.data import PairCrops

out = Path(sys.argv[1]); total = int(sys.argv[2]); workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0; split = sys.argv[5] if len(sys.argv) > 5 else "train"
out.mkdir(parents=True, exist_ok=True)
SH = 4096; C = 256
ds = PairCrops(split, crop=C, run=24, seed=seed, n_crops=1)
dl = DataLoader(ds, batch_size=256, num_workers=workers, prefetch_factor=2)
A = np.empty((SH, 3, C, C), np.uint8); B = np.empty_like(A); E = np.empty((SH, C // 16, C // 16), np.float16)
k = 0; shard = len(list(out.glob("e_*.npy"))); done = 0; t = time.time()
for batch in dl:
    n = min(len(batch["a"]), SH - k)
    A[k:k + n] = batch["a"][:n].numpy(); B[k:k + n] = batch["b"][:n].numpy(); E[k:k + n] = batch["e"][:n].numpy(); k += n
    if k == SH:
        perm = np.random.default_rng(seed * 100003 + shard).permutation(SH)
        np.save(out / f"a_{shard:04d}.npy", A[perm]); np.save(out / f"b_{shard:04d}.npy", B[perm]); np.save(out / f"e_{shard:04d}.npy", E[perm])
        done += SH; shard += 1; k = 0
        print(f"shard {shard} {done}/{total} {done / (time.time() - t):.0f} samples/s", flush=True)
        if done >= total: break
