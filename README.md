# anime-dedup

A learned duplicate-frame detector for anime. Given frame A and frame B it answers one question:
is B the same picture as A (only compression noise differs), or a new frame?

- One fixed decision. There is no sensitivity or threshold option.
- Works on the decoded frames at any resolution; internally frames of 720p and above are area-downscaled to 540p.
- About 1.0 ms per 1080p frame on an RTX 3090 in plain PyTorch fp16 (network alone 0.5 ms), 873k parameters.
- Two frames in, one decision out; no temporal window.

```python
from dedup.infer import AnimeDedup
dedup = AnimeDedup("weights/dedupnet_v2.pt")     # or weights/dedupnet_v2.onnx with your own runtime
drop = dedup(frame)                              # stateful: True when `frame` repeats the last kept frame
same = dedup.is_duplicate(frame_a, frame_b)      # stateless pair test
```

## What counts as a duplicate

A duplicate is the same picture up to compression artefacts. Any real change of the picture is a new frame:
a mouth flap, a blink, falling snow or other particles while the characters hold still, a blinking light,
a slow pan, a fade step, a subtitle appearing. Grain or texture overlays that change every frame also make
every frame new. Film-sourced shows (grain and gate weave on every frame) therefore contain almost no
duplicates under this definition and are kept out of the benchmark.

## Results (held-out test set)

25 shows that never appear in training or validation, 80 thirty-second segments from 35 videos, every method scored on the
same 288,000 frame pairs with one fixed threshold. `keep` = share of real changes kept, `dup` = share of
duplicates detected. Tiers: clean = high-bitrate encode of a noise-free master; high = YouTube 1080p
(H.264 / VP9 / AV1) and x264 CRF 18; medium = YouTube 720p, x264 CRF 26, x265 CRF 30; low = YouTube 480p,
x264 720p CRF 30, SVT-AV1 720p CRF 45; very low = YouTube 360p, x264 480p CRF 34.

| method (keep % / dup %) | clean | high | medium | low | very low | worst of high, medium, low |
|---|---|---|---|---|---|---|
| **DedupNet v2**, reference = last kept frame | 99.80 / 99.99 | 99.70 / 99.95 | 99.50 / 99.62 | 99.33 / 99.20 | 99.17 / 98.80 | 99.2 |
| **DedupNet v2**, reference = previous frame | 99.74 / 100.00 | 99.61 / 99.97 | 99.41 / 99.75 | 99.23 / 99.72 | 98.95 / 99.06 | 99.2 |
| DedupNet v1, reference = previous frame | 99.73 / 100.00 | 99.68 / 99.92 | 99.67 / 99.54 | 99.55 / 99.57 | 99.37 / 98.44 | 99.5 |
| DedupNet v1, reference = last kept frame | 99.77 / 100.00 | 99.75 / 99.89 | 99.74 / 99.41 | 99.59 / 98.93 | 99.47 / 97.79 | 98.9 |
| TAS `block`, threshold tuned on validation (2.46) | 99.15 / 100.00 | 98.81 / 99.96 | 98.62 / 99.81 | 98.20 / 99.79 | 98.28 / 99.02 | 98.2 |
| TAS `block`, default 5.0 | 93.60 / 100.00 | 93.17 / 100.00 | 92.86 / 99.99 | 92.60 / 99.96 | 92.17 / 99.71 | 92.6 |
| VDecimate / TDecimate block metric, default 1.1 % | 98.79 / 100.00 | 98.53 / 99.90 | 97.20 / 99.85 | 94.17 / 99.84 | 91.31 / 99.67 | 94.2 |
| FFmpeg mpdecimate, defaults | 94.27 / 100.00 | 94.03 / 100.00 | 91.97 / 99.93 | 88.04 / 99.91 | 85.20 / 99.84 | 88.0 |
| DDFI (SSIM 0.999 + max diff 40) | 99.44 / 50.81 | 98.59 / 97.79 | 97.27 / 98.35 | 96.21 / 99.45 | 95.18 / 99.34 | 96.2 |
| Eisai Lab classifier (Chen et al. 2022) | 92.37 / 99.97 | 90.64 / 99.68 | 88.26 / 99.73 | 85.77 / 99.83 | 85.58 / 99.64 | 85.8 |
| TAS SSIM 0.965 @224 | 56.40 / 100.00 | 55.08 / 100.00 | 54.54 / 100.00 | 52.96 / 100.00 | 50.59 / 100.00 | 53.0 |
| TAS MSE 35 @224 | 59.82 / 100.00 | 59.59 / 100.00 | 58.38 / 100.00 | 56.70 / 100.00 | 53.97 / 100.00 | 56.7 |
| RIFE static test (SSIM 32x32 > 0.996) | 79.12 / 97.87 | 77.03 / 99.98 | 75.57 / 99.98 | 73.98 / 99.99 | 70.08 / 99.97 | 74.0 |

All 22 baselines, default and tuned, are in [COMPARISON.md](COMPARISON.md).

Two weights are shipped. `dedupnet_v2.pt` is the recommended one: it was trained with more long-gap reference
pairs and calibrated for both modes, so it holds at least 98.4 % on every tier in pipeline mode (reference =
last kept frame). `dedupnet_v1.pt` keeps slightly more subtle changes when each frame is compared with the
previous one, but misses more duplicates on very low quality sources in pipeline mode.

Over every pair of every test encode (1,152,315 pairs, 1,585 encodes), v2 in pipeline mode: clean 99.80 / 99.98,
high 99.70 / 99.91, medium 99.57 / 99.52, low 99.29 / 99.29, very low 99.06 / 98.41.

Where the difference comes from: share of pairs called "changed", by true strength of the change
(RMS levels in the most-changed 16x16 region; below 0.35 is a duplicate, above 2.5 a change), v2, previous-frame mode.

```
% called CHANGED               0-0.1   0.1-0.2  0.2-0.35     2.5-4       4-6      6-10     10-30    30-inf
pairs (all tiers)              17483     15653      9887      4386      5328     13984     44794    152448
clean  DedupNet                  0.0       0.0       0.0      89.4      98.8      99.8     100.0     100.0
clean  block 5.0 (default)       0.0       0.0       0.0       0.7      10.7      70.7      98.6     100.0
clean  block 2.456 (tuned)       0.0       0.0       0.0      65.8      95.2      99.4     100.0     100.0
clean  vdecimate 1.1             0.0       0.0       0.0      56.4      88.7      99.4     100.0     100.0
high   DedupNet                  0.0       0.0       0.1      84.9      98.1      99.5     100.0     100.0
high   block 5.0 (default)       0.0       0.0       0.0       0.6       9.3      65.9      98.2     100.0
high   block 2.456 (tuned)       0.0       0.1       0.0      57.9      89.8      98.7     100.0     100.0
high   vdecimate 1.1             0.0       0.1       0.2      49.8      84.2      99.1     100.0     100.0
medium DedupNet                  0.2       0.2       0.4      77.1      95.6      99.5     100.0     100.0
medium block 5.0 (default)       0.0       0.0       0.0       0.7       7.0      61.2      98.2     100.0
medium block 2.456 (tuned)       0.2       0.1       0.4      53.5      85.9      98.4      99.9     100.0
medium vdecimate 1.1             0.1       0.1       0.5      30.8      64.4      93.5      99.4     100.0
low    DedupNet                  0.2       0.3       0.5      72.5      92.8      99.1      99.9     100.0
low    block 5.0 (default)       0.0       0.1       0.0       1.8       6.7      56.3      97.6     100.0
low    block 2.456 (tuned)       0.1       0.3       0.3      42.9      79.6      97.2      99.8     100.0
low    vdecimate 1.1             0.1       0.1       0.3       9.3      28.3      71.2      97.4     100.0
verylo DedupNet                  0.7       1.1       1.3      68.4      87.3      98.1      99.7     100.0
verylo block 5.0 (default)       0.2       0.3       0.3      13.9      17.7      49.0      93.9     100.0
verylo block 2.456 (tuned)       0.8       0.9       1.5      53.1      80.7      95.0      99.5     100.0
verylo vdecimate 1.1             0.3       0.4       0.3      14.7      21.4      41.8      91.9      99.8
```

## How the labels are made

Nobody labelled frames by hand. Every source video is downloaded in several independent encodes of the same
frames (H.264, VP9 and AV1 at 1080p and 720p). For one frame pair, the signed frame differences of the encodes
share the true change but not the compression noise, so the mean product over pairs of encodes estimates the
energy of the true change with the noise cancelled (`dedup/consensus.py`). A pair is a duplicate when that
strength stays below 0.35 in every 16x16 cell, changed when it exceeds 2.5 somewhere, undecided in between.

Labels are then made encode-aware (`dedup/labels.py`, `EncodeAware`): a low-bitrate encoder can skip a small
change on the frame where it happens and deliver it a frame or two later. For that encode the frame the master
calls "changed" shows nothing and a "duplicate" frame visibly changes, so both become undecided for that encode.
Undecided pairs (5 to 11 % depending on the tier) are neither trained on nor scored, for any method.

A blind check of 200 test pairs by two vision models (labels hidden, `data/meta/audit_v1_*.json`): of 44 pairs labelled
duplicate, 43 were judged "same" and none "changed"; all 16 clear changes were judged "changed"; subtle changes
(strength 2.5 to 6) split 15 changed / 17 same / 8 unsure, i.e. they sit at the edge of visibility.

## Model and training

`dedup/model.py`: an early-fusion CNN on (A, B - A, |B - A|) at working resolution, stride 16, with a per-cell
change map as auxiliary output and a small head on max- and mean-pooled features. Trained on full frames
(`train_full.py`): CPU workers decode pairs from every encode of the training segments, the pairs sit in VRAM
ring buffers, and batches are sampled and augmented on the GPU. BatchNorm statistics are recomputed at the end
and one calibration offset, measured on the validation split, is folded into the last bias.

## Reproduce

```
scripts/find_candidates.py, probe_formats.py, make_plan.py   # video list and show-level split (data/meta)
scripts/fetch.py data/meta/plan.jsonl                         # download encodes, cut segments
scripts/label_all.py                                          # consensus statistics
scripts/encode_tiers.py val|test|train                        # controlled re-encodes
scripts/build_valframes.py val data/cache/val2 12 6
python train_full.py --name run --val data/cache/val2 --iters 3e6 --p_far 0.5 --far_depth 8
scripts/score.py --split test --tag t --model weights/dedupnet_v2.pt --window 360 --per_tier 2 --chain
scripts/report.py t,base_test360 --tune <val tags>
```

Frames and videos are not part of this repository; `data/meta/` holds the video ids, split and fetch plan.

## Labels in this repository

`data/labels/<video id>.<segment>.npz` holds, for every consecutive frame pair of a segment, the frame index of
the second frame and the master change strength (plus its local, low-frequency and chroma components).
Segment times are in `data/meta/plan.jsonl`, the show-level split in `data/meta/videos.json`.
Duplicate: strength < 0.35. Changed: strength > 2.5. The per-encode refinement is recomputed from the frames.

## License and credit

- Code (`dedup/`, `scripts/`, `train*.py`): GNU AGPL v3.0, see [LICENSE](LICENSE).
- Weights, labels and documentation (`weights/`, `data/labels/`, `data/meta/`, the `.md` files):
  CC BY-SA 4.0, see [LICENSE-CC-BY-SA-4.0](LICENSE-CC-BY-SA-4.0).

If you use, redistribute or build on any of it, credit it as
**DedupNet by NevermindNilas, https://github.com/NevermindNilas/anime-dedup**, say whether you changed it, and keep
derived code under the AGPL-3.0 and adapted weights or labels under CC BY-SA 4.0. Details are in [NOTICE](NOTICE).
