"""Full working-resolution frame pairs for fast GPU validation.

usage: build_valframes.py <split> <out dir> [pairs per (segment, encode)] [encodes per segment]
Writes one group per working size: a_<H>x<W>.npy, b_..., s_... (strength), m_... (json meta)
"""
import sys, json, random
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.data import segment_list, load_strength, encodes_of, Reader
from dedup.labels import T_LO, T_HI, EncodeAware, encode_rms, to_grid, luma_u8
import torch

split, out = sys.argv[1], Path(sys.argv[2]); per = int(sys.argv[3]) if len(sys.argv) > 3 else 16; nenc = int(sys.argv[4]) if len(sys.argv) > 4 else 4
out.mkdir(parents=True, exist_ok=True); rng = random.Random(7)
G = {}
for seg in segment_list(split):
    idx, cells = load_strength(seg); encs, t0 = encodes_of(seg)
    S = np.asarray(cells, dtype=np.float32).reshape(len(idx), -1).max(1)
    pos = {int(n): k for k, n in enumerate(idx)}
    for enc, flag in rng.sample(encs, min(nenc, len(encs))):
        # one contiguous window of 3*per pairs; keep `per` of them, favouring duplicates and weak changes
        start = rng.randint(int(idx[0]) - 1, max(int(idx[0]) - 1, int(idx[-1]) - 3 * per))
        try: rd = Reader(enc, t0 if flag == -1 else None, start, threads=2)
        except Exception as e: print("skip", enc, e); continue
        prev = None; cand = []; ea = EncodeAware()
        for _ in range(3 * per + 4):
            try: n, x = next(rd)
            except Exception: break
            y = luma_u8(x)
            if prev is not None and n == prev[0] + 1 and n in pos:
                gh, gw = -(-x.shape[-2] // 16), -(-x.shape[-1] // 16)
                st = float(ea.step(to_grid(torch.from_numpy(np.asarray(cells[pos[n]], dtype=np.float32)), gh, gw), encode_rms(prev[2], y, gh, gw)).max())
                cand.append((prev[1], x, st, n))
            prev = (n, x, y)
        rd.close()
        cand = cand[3:]                         # the first pairs only warm up the encode-aware state
        if not cand: continue
        w = [3.0 if c[2] < T_LO else 2.0 if c[2] < 6 else 1.0 for c in cand]
        pick = set()
        while len(pick) < min(per, len(cand)): pick.add(rng.choices(range(len(cand)), w)[0])
        for i in sorted(pick):
            a, b, s, n = cand[i]; key = tuple(b.shape[-2:])
            g = G.setdefault(key, dict(a=[], b=[], s=[], m=[]))
            g["a"].append(a.numpy()); g["b"].append(b.numpy()); g["s"].append(s); g["m"].append([seg.parent.name, seg.name, enc.stem, n])
    print(seg, {k: len(v["s"]) for k, v in G.items()}, flush=True)
for (h, w), g in G.items():
    np.save(out / f"a_{h}x{w}.npy", np.stack(g["a"])); np.save(out / f"b_{h}x{w}.npy", np.stack(g["b"])); np.save(out / f"s_{h}x{w}.npy", np.array(g["s"], np.float32))
    json.dump(g["m"], open(out / f"m_{h}x{w}.json", "w"))
