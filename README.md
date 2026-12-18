# anime-dedup

A learned duplicate-frame detector for anime. Given frame A and frame B it answers one question:
is B the same picture as A (only compression noise differs), or a new frame?

- One fixed decision. There is no sensitivity or threshold option.
- Works on the decoded frames at any resolution; internally frames of 720p and above are area-downscaled to 540p.
- About 1.1 ms per 1080p frame on an RTX 3090 in plain PyTorch fp16 (network alone 0.5 ms), 873k parameters.

```python
from dedup.infer import AnimeDedup
dedup = AnimeDedup("weights/dedupnet_v1.pt")     # or weights/dedupnet_v1.onnx with your own runtime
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

27 shows that never appear in training or validation, 89 thirty-second segments, every method scored on the
same frame pairs with one fixed threshold. `keep` = share of real changes kept, `dup` = share of duplicates
detected. Tiers: clean = high-bitrate encode of a noise-free master; high = YouTube 1080p (H.264 / VP9 / AV1)
and x264 CRF 18; medium = YouTube 720p, x264 CRF 26, x265 CRF 30; low = YouTube 480p, x264 720p CRF 30,
SVT-AV1 720p CRF 45; very low = YouTube 360p, x264 480p CRF 34.

Same frame pairs for every method (360-pair windows, two encodes per tier per segment; about 44k changed and 8-10k duplicate pairs per tier):

| method (keep % / dup %) | clean | high | medium | low | very low | worst of high, medium, low |
|---|---|---|---|---|---|---|
| **DedupNet v1** (fixed decision) | 99.73 / 100.00 | 99.68 / 99.92 | 99.67 / 99.54 | 99.55 / 99.57 | 99.37 / 98.44 | 99.54 |
| **DedupNet v1**, reference = last kept frame | 99.77 / 100.00 | 99.75 / 99.89 | 99.74 / 99.41 | 99.59 / 98.93 | 99.47 / 97.79 | 98.93 |
| TAS `block`, default 5.0 | 93.60 / 100.00 | 93.17 / 100.00 | 92.86 / 99.99 | 92.60 / 99.96 | 92.17 / 99.71 | 92.60 |
| TAS `block`, tuned 2.46 | 99.15 / 100.00 | 98.81 / 99.96 | 98.62 / 99.81 | 98.20 / 99.79 | 98.28 / 99.02 | 98.20 |
| VDecimate / TDecimate block metric, default 1.1 % | 98.79 / 100.00 | 98.53 / 99.90 | 97.20 / 99.85 | 94.17 / 99.84 | 91.31 / 99.67 | 94.17 |
| VDecimate block metric, tuned 0.81 % | 99.77 / 99.97 | 99.62 / 99.25 | 98.80 / 98.93 | 97.03 / 99.75 | 94.97 / 99.51 | 97.03 |
| FFmpeg mpdecimate, defaults | 94.27 / 100.00 | 94.03 / 100.00 | 91.97 / 99.93 | 88.04 / 99.91 | 85.20 / 99.84 | 88.04 |
| mpdecimate hi test only, tuned | 99.22 / 99.98 | 99.22 / 99.43 | 98.50 / 98.77 | 97.21 / 99.53 | 95.97 / 99.30 | 97.21 |
| Eisai Lab classifier (Chen et al. 2022) | 92.37 / 99.97 | 90.64 / 99.68 | 88.26 / 99.73 | 85.77 / 99.83 | 85.58 / 99.64 | 85.77 |
| Eisai Lab classifier, tuned offset | 97.08 / 99.63 | 95.75 / 98.64 | 93.70 / 98.97 | 92.47 / 99.36 | 92.53 / 98.57 | 92.47 |
| DDFI (SSIM 0.999 + max diff 40) | 99.44 / 50.81 | 98.59 / 97.79 | 97.27 / 98.35 | 96.21 / 99.45 | 95.18 / 99.34 | 96.21 |
| TAS SSIM 0.965 + pixel guard 40 | 92.07 / 99.74 | 91.40 / 98.32 | 90.19 / 98.64 | 87.90 / 99.54 | 85.84 / 99.46 | 87.90 |
| TAS SSIM 0.965 @224 | 56.40 / 100.00 | 55.08 / 100.00 | 54.54 / 100.00 | 52.96 / 100.00 | 50.59 / 100.00 | 52.96 |
| SSIM @224, tuned 0.9969 | 95.47 / 63.35 | 90.54 / 99.77 | 89.04 / 99.81 | 87.05 / 99.82 | 84.06 / 99.89 | 87.05 |
| TAS MSE 35 @224 | 59.82 / 100.00 | 59.59 / 100.00 | 58.38 / 100.00 | 56.70 / 100.00 | 53.97 / 100.00 | 56.70 |
| RIFE static test (SSIM 32x32 > 0.996) | 79.12 / 97.87 | 77.03 / 99.98 | 75.57 / 99.98 | 73.98 / 99.99 | 70.08 / 99.97 | 73.98 |
| RIFE-ncnn skip (PSNR >= 60 dB) | 99.85 / 50.30 | 99.58 / 95.30 | 99.41 / 96.33 | 99.19 / 99.15 | 99.05 / 98.84 | 95.30 |
| FFmpeg freezedetect (noise 0.001) | 91.46 / 66.85 | 83.74 / 99.87 | 83.96 / 99.89 | 82.88 / 99.87 | 81.82 / 99.93 | 82.88 |
| Flowframes fuzz < 2 % | 65.02 / 100.00 | 64.73 / 100.00 | 63.88 / 100.00 | 62.03 / 100.00 | 59.57 / 99.99 | 62.03 |
| PSNR, tuned 47.4 dB | 96.29 / 86.67 | 93.28 / 99.86 | 92.77 / 99.87 | 91.94 / 99.86 | 91.36 / 99.85 | 91.94 |
| max pixel difference <= 40 | 91.74 / 99.74 | 91.10 / 98.32 | 89.91 / 98.64 | 87.58 / 99.54 | 85.58 / 99.46 | 87.58 |

DedupNet v1 over every pair of every test encode (890k changed, 162k duplicate pairs): clean 99.72 / 99.97, high 99.63 / 99.88, medium 99.61 / 99.55, low 99.41 / 99.33, very low 99.20 / 98.36.

Baselines are re-implemented from their sources in `dedup/baselines.py`; "tuned" means one threshold per method
chosen on the validation split. The full table with all 22 baselines is in `data/meta/test_report_v1.json`.

Where the difference comes from: share of pairs called "changed", by true strength of the change
(RMS levels in the most-changed 16x16 region; below 0.35 is a duplicate, above 2.5 a change).

```
% called CHANGED               0-0.1   0.1-0.2  0.2-0.35     2.5-4       4-6      6-10     10-30    30-inf
pairs (all tiers)              17483     15653      9887      4386      5328     13984     44794    152448
clean  DedupNet                  0.0       0.0       0.0      88.6      98.5     100.0     100.0     100.0
clean  block 5.0 (default)       0.0       0.0       0.0       0.7      10.7      70.7      98.6     100.0
clean  block 2.456 (tuned)       0.0       0.0       0.0      65.8      95.2      99.4     100.0     100.0
clean  vdecimate 1.1             0.0       0.0       0.0      56.4      88.7      99.4     100.0     100.0
high   DedupNet                  0.0       0.1       0.1      85.9      99.0     100.0     100.0     100.0
high   block 5.0 (default)       0.0       0.0       0.0       0.6       9.3      65.9      98.2     100.0
high   block 2.456 (tuned)       0.0       0.1       0.0      57.9      89.8      98.7     100.0     100.0
high   vdecimate 1.1             0.0       0.1       0.2      49.8      84.2      99.1     100.0     100.0
medium DedupNet                  0.5       0.3       0.7      84.9      99.2      99.9     100.0     100.0
medium block 5.0 (default)       0.0       0.0       0.0       0.7       7.0      61.2      98.2     100.0
medium block 2.456 (tuned)       0.2       0.1       0.4      53.5      85.9      98.4      99.9     100.0
medium vdecimate 1.1             0.1       0.1       0.5      30.8      64.4      93.5      99.4     100.0
low    DedupNet                  0.2       0.4       1.0      81.3      98.0      99.3     100.0     100.0
low    block 5.0 (default)       0.0       0.1       0.0       1.8       6.7      56.3      97.6     100.0
low    block 2.456 (tuned)       0.1       0.3       0.3      42.9      79.6      97.2      99.8     100.0
low    vdecimate 1.1             0.1       0.1       0.3       9.3      28.3      71.2      97.4     100.0
verylo DedupNet                  1.2       1.6       2.3      76.4      95.8      98.9      99.8     100.0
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
python train_full.py --name run --val data/cache/val2 --iters 3e6
scripts/score.py --split test --tag t --model weights/dedupnet_v1.pt --window 360 --per_tier 2
scripts/report.py t,base_test360 --tune <val tags>
```

Frames and videos are not part of this repository; `data/meta/` holds the video ids, split and fetch plan.

## Labels in this repository

`data/labels/<video id>.<segment>.npz` holds, for every consecutive frame pair of a segment, the frame index of
the second frame and the master change strength (plus its local, low-frequency and chroma components).
Segment times are in `data/meta/plan.jsonl`, the show-level split in `data/meta/videos.json`.
Duplicate: strength < 0.35. Changed: strength > 2.5. The per-encode refinement is recomputed from the frames.
