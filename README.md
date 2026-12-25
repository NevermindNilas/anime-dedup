# anime-dedup

A learned duplicate-frame detector for anime. Given frame A and frame B it answers one question:
is B the same picture as A (only compression noise differs), or a new frame?

- One fixed decision. There is no sensitivity or threshold option.
- Works on the decoded frames at any resolution; internally frames of 720p and above are area-downscaled to 540p.
- About 0.28 ms per 1080p frame on an RTX 3090 with the CUDA kernel (`dedup/fast.py`), about 1.0 ms in plain PyTorch fp16; 735k parameters.
- Two frames in, one decision out; no temporal window.

```python
from dedup.fast import FastDedup                 # one CUDA kernel; build it once with `cuda/build.sh infer`
dedup = FastDedup("weights/dedupnet_v3.pt")
drop = dedup(frame)                              # stateful: True when `frame` repeats the last kept frame
same = dedup.is_duplicate(frame_a, frame_b)      # stateless pair test

from dedup.infer import AnimeDedup               # the same interface in plain PyTorch, for v1, v2 and v3
dedup = AnimeDedup("weights/dedupnet_v3.pt")     # or weights/dedupnet_v3.onnx with your own runtime
```

`FastDedup` has only been run on Linux with an RTX 3090, and there is no Windows build. Elsewhere use `AnimeDedup` or the ONNX file; there v3 takes
about as long as v2.

`dedupnet_v3.pth` is a plain state dict, but not a drop-in replacement for `dedupnet_v2.pth`: the network and its layer names are different.

```python
import torch
from dedup.model_v3 import DedupNetV3, fuse
net = fuse(DedupNetV3(width=(16, 32, 64, 112), blocks=(1, 2, 2)))
net.load_state_dict(torch.load("weights/dedupnet_v3.pth"))
logit = net.eval()(ref, cur)[0]                  # two (N, 3, H, W) RGB tensors in 0..1 at working resolution; logit > 0: a new frame
```

## What counts as a duplicate

A duplicate is the same picture up to compression artefacts. Any real change of the picture is a new frame:
a mouth flap, a blink, falling snow or other particles while the characters hold still, a blinking light,
a slow pan, a fade step, a subtitle appearing. Grain or texture overlays that change every frame also make
every frame new. Film-sourced shows (grain and gate weave on every frame) therefore contain almost no
duplicates under this definition and are kept out of the benchmark.

## Results (held-out test set)

23 shows that never appear in training or validation, 77 thirty-second segments from 33 videos, every method scored on the
same 277,200 frame pairs with one fixed threshold. `keep` = share of real changes kept, `dup` = share of
duplicates detected. Tiers: clean = high-bitrate encode of a noise-free master; high = YouTube 1080p
(H.264 / VP9 / AV1) and x264 CRF 18; medium = YouTube 720p, x264 CRF 26, x265 CRF 30; low = YouTube 480p,
x264 720p CRF 30, SVT-AV1 720p CRF 45; very low = YouTube 360p, x264 480p CRF 34.

| method (keep % / dup %) | clean | high | medium | low | very low | worst of high, medium, low |
|---|---|---|---|---|---|---|
| **DedupNet v3**, reference = last kept frame | 99.90 / 99.98 | 99.86 / 99.90 | 99.81 / 99.73 | 99.67 / 99.01 | 99.43 / 98.48 | 99.0 |
| **DedupNet v3**, reference = previous frame | 99.88 / 100.00 | 99.83 / 99.96 | 99.77 / 99.80 | 99.63 / 99.61 | 99.32 / 99.02 | 99.6 |
| DedupNet v2, reference = last kept frame | 99.80 / 99.99 | 99.69 / 99.94 | 99.49 / 99.61 | 99.32 / 99.18 | 99.23 / 98.76 | 99.2 |
| DedupNet v2, reference = previous frame | 99.73 / 100.00 | 99.60 / 99.97 | 99.39 / 99.74 | 99.22 / 99.71 | 99.05 / 99.03 | 99.2 |
| DedupNet v1, reference = last kept frame | 99.77 / 100.00 | 99.74 / 99.89 | 99.73 / 99.39 | 99.58 / 98.92 | 99.46 / 97.76 | 98.9 |
| DedupNet v1, reference = previous frame | 99.72 / 100.00 | 99.67 / 99.92 | 99.65 / 99.52 | 99.53 / 99.58 | 99.35 / 98.42 | 99.5 |
| TAS `block`, threshold tuned on validation (2.46) | 99.14 / 100.00 | 98.87 / 99.96 | 98.79 / 99.83 | 98.47 / 99.80 | 98.46 / 99.00 | 98.5 |
| TAS `block`, default 5.0 | 94.09 / 100.00 | 93.64 / 100.00 | 93.32 / 99.99 | 93.03 / 99.96 | 92.50 / 99.70 | 93.0 |
| VDecimate / TDecimate block metric, default 1.1 % | 98.78 / 100.00 | 98.55 / 99.90 | 97.44 / 99.84 | 94.60 / 99.86 | 91.62 / 99.66 | 94.6 |
| FFmpeg mpdecimate, defaults | 94.77 / 100.00 | 94.52 / 100.00 | 92.38 / 99.93 | 88.33 / 99.92 | 85.39 / 99.84 | 88.3 |
| DDFI (SSIM 0.999 + max diff 40) | 99.46 / 50.82 | 98.62 / 97.82 | 97.43 / 98.37 | 96.49 / 99.48 | 95.36 / 99.37 | 96.5 |
| Eisai Lab classifier (Chen et al. 2022) | 92.79 / 99.97 | 91.00 / 99.71 | 88.55 / 99.74 | 86.01 / 99.84 | 85.88 / 99.66 | 86.0 |
| TAS SSIM 0.965 @224 | 56.59 / 100.00 | 55.27 / 100.00 | 54.72 / 100.00 | 53.10 / 100.00 | 50.68 / 100.00 | 53.1 |
| TAS MSE 35 @224 | 60.09 / 100.00 | 59.86 / 100.00 | 58.65 / 100.00 | 56.91 / 100.00 | 54.10 / 100.00 | 56.9 |
| RIFE static test (SSIM 32x32 > 0.996) | 79.22 / 97.81 | 77.24 / 99.98 | 75.74 / 99.98 | 74.15 / 100.00 | 70.24 / 99.97 | 74.1 |

All 22 baselines, default and tuned, are in [COMPARISON.md](COMPARISON.md).

Three versions are shipped. `dedupnet_v3.pt` is the recommended one. Against v2 on this test set it makes 37 % fewer errors in pipeline mode
(reference = last kept frame; 780 instead of 1,237) and 44 % fewer against the previous frame (781 instead of 1,389). The gain is in real changes kept,
which is higher in every tier. The price is slightly more missed duplicates in several tiers, most visibly on low and very low quality sources
in pipeline mode (99.01 / 98.48 % detected, v2: 99.18 / 98.76 %). `dedupnet_v2.pt` remains the better choice if missed duplicates on such sources
matter most. On a second set of 11 further shows v3 is level with v2, and `dedupnet_v1.pt` keeps more real changes than both
(see [COMPARISON.md](COMPARISON.md)).

Correction (December 2026): earlier versions of this table used 80 segments from 25 shows. Two of those shows are also in the training split
under another title (*Kekkaishi no Ichirinka* = *Bride of the Barrier Master*, *Chi-Fuyo* = *The Laid-Off Cheat-Granting Mage*), and one validation
show is (*Hotaru no Yomeiri* = *Firefly Wedding*). Their segments (`data/v3/meta/exclude.json`) are left out of every row now; the DedupNet v1 and v2
rows moved by at most 0.1 points. "Tuned" thresholds of the other methods are unchanged.

v3 was not scored on every pair of every test encode; the figures for v1 and v2 are in [COMPARISON.md](COMPARISON.md).

Where the difference comes from: share of pairs called "changed", by true strength of the change
(RMS levels in the most-changed 16x16 region; below 0.35 is a duplicate, above 2.5 a change), v2, previous-frame mode, all 80 segments.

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

v3, `dedup/model_v3.py`: the layout of v2 (early fusion of A, B - A and |B - A|, stride 16, a per-cell change map, a head on max- and mean-pooled
features) without BatchNorm. The convolutions are weight-standardized in training and fold into ordinary ones, a global context shift replaces the
normalization, and the widest stage has 112 channels instead of 128: 734,674 parameters (v2: 872,690) and 3.32 GMAC per 540p pair (v2: 3.62).

Training (`train_v3.py`) runs without PyTorch autograd or cuDNN. Every step of the pipeline is a CUDA kernel in `cuda/`: colour conversion and
scaling of decoded planes, the consensus labels and their encode-aware refinement (`ingest.cu`), convolutions and their input gradients (`conv.cu`),
weight gradients (`wgrad.cu`), head, loss, weight standardization, optimizer and weight average (`head.cu`). A C++ pool (`loader.cpp`) decodes on CPU
threads and NVDEC into pinned memory; `dedup/pool.py` keeps the frames in VRAM ring buffers and draws balanced batches. On an RTX 3090 the last run
consumed about 2,800 pairs/s, with the GPU at its power limit in 116 of 120 samples; the training pipeline of v2 consumed about 1,075.

Training data: 1,819 segments with 1,339,270 labelled pairs (v2: 382 segments, 281,499 pairs), labelled on the GPU by `scripts/label_gpu.py`. The first
44 minutes used all of them; the last 32 minutes used 1,807 (1,330,745 pairs), without the shows named in the correction above and two segments with broken
downloads, and placed 60 % of the decoding jobs around weak changes and duplicates. The calibration offset (-2.0) was chosen on the validation splits by
`scripts/calibrate_v3.py`, without the test sets, and is folded into the last bias.

v1 and v2, `dedup/model.py`: an early-fusion CNN on (A, B - A, |B - A|) at working resolution, stride 16, with a per-cell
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

For v3 (needs an NVIDIA GPU, `nvcc` and the FFmpeg development libraries):

```
for k in conv wgrad head ingest infer; do cuda/build.sh $k; done; cuda/build_loader.sh
scripts/fetch_segments.py data/v3/meta/plan.jsonl --root data/v3     # download the segments (plan and split: scripts/make_plan_v3.py)
scripts/label_gpu.py data/v3                                  # consensus labels
scripts/encode_train_v3.py 6                                  # one re-encode per training segment
python train_v3.py --name a --minutes 76 --width 16,32,64,112 --p_far 0.4 --p_re 0.3 --p_focus 0      # stopped after 44 minutes
python train_v3.py --name b --minutes 32 --width 16,32,64,112 --resume runs/a/state.pt --restart --lr 1.2e-3 --warm 0.01 --p_far 0.6
scripts/score_fast.py --split val --window 360 --per_tier 2 --tag b --models o15=runs/b/final.pt@-1.5,o20=runs/b/final.pt@-2.0   # and val2
scripts/calibrate_v3.py o15,o20 --new b:b
scripts/export_v3.py runs/b/final.pt weights/dedupnet_v3 --offset -2.0
```

Frames and videos are not part of this repository; `data/meta/` and `data/v3/meta/` hold the video ids, split and fetch plan.

## Labels in this repository

`data/labels/<video id>.<segment>.npz` holds, for every consecutive frame pair of a segment, the frame index of
the second frame and the master change strength (plus its local, low-frequency and chroma components).
Segment times are in `data/meta/plan.jsonl`, the show-level split in `data/meta/videos.json`.
`data/v3/labels/` and `data/v3/meta/` hold the same for the segments added for v3; `data/v3/meta/exclude.json` lists the segments that must
not be scored or trained on.
Duplicate: strength < 0.35. Changed: strength > 2.5. The per-encode refinement is recomputed from the frames.

## License and credit

- Code (`dedup/`, `cuda/`, `scripts/`, `tests/`, `train*.py`): GNU AGPL v3.0, see [LICENSE](LICENSE).
- Weights, labels and documentation (`weights/`, `data/labels/`, `data/meta/`, `data/v3/`, the `.md` files):
  CC BY-SA 4.0, see [LICENSE-CC-BY-SA-4.0](LICENSE-CC-BY-SA-4.0).

If you use, redistribute or build on any of it, credit it as
**DedupNet by NevermindNilas, https://github.com/NevermindNilas/anime-dedup**, say whether you changed it, and keep
derived code under the AGPL-3.0 and adapted weights or labels under CC BY-SA 4.0. Details are in [NOTICE](NOTICE).
