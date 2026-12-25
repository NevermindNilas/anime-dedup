# DedupNet vs existing duplicate-frame detectors

Held-out test set: 23 shows never seen in training or validation, 77 thirty-second segments from 33 videos. Every method is scored on the same
frame pairs (360-pair windows, two encodes per tier per segment: 277,200 pairs, about 42k changed and 7-10k duplicate per tier) with
one fixed threshold. "default" is the method's own default; "tuned" is one threshold per method fitted on the validation split.
5-11 % of pairs (changes too faint to label reliably) are excluded for every method.

DedupNet takes two frames. "reference = last kept frame" is pipeline mode: each frame is compared with the last frame that was kept,
as TheAnimeScripter's detectors do; the other rows compare each frame with the one before it.

Correction (December 2026): earlier versions of this table used 80 segments from 25 shows. Two of those shows are also in the training split
under another title (*Kekkaishi no Ichirinka* = *Bride of the Barrier Master*, *Chi-Fuyo* = *The Laid-Off Cheat-Granting Mage*), and one validation
show is (*Hotaru no Yomeiri* = *Firefly Wedding*). Their segments (`data/v3/meta/exclude.json`) are left out of every row now; the DedupNet v1 and v2
rows moved by at most 0.1 points. "Tuned" thresholds of the other methods are unchanged.

## Summary

Error rates averaged over the high, medium and low tiers. Worst tier = lowest of (real changes kept, duplicates detected).

| Method | Real changes dropped | Duplicates missed | Worst of high / medium / low | Worst of all five tiers |
|---|---|---|---|---|
| **DedupNet v3** | 0.25% | 0.21% | 99.6% | 99.0% |
| DedupNet v1 | 0.38% | 0.33% | 99.5% | 98.4% |
| DedupNet v2 | 0.60% | 0.19% | 99.2% | 99.0% |
| DedupNet v2, reference = last kept frame | 0.50% | 0.42% | 99.2% | 98.8% |
| **DedupNet v3**, reference = last kept frame | 0.22% | 0.45% | 99.0% | 98.5% |
| DedupNet v1, reference = last kept frame | 0.32% | 0.60% | 98.9% | 97.8% |
| TAS `block`, tuned (2.456) | 1.29% | 0.14% | 98.5% | 98.5% |
| mpdecimate, hi test only, tuned (347.9) | 1.51% | 0.73% | 97.6% | 96.2% |
| VDecimate / TDecimate block metric, tuned (0.8132) | 1.41% | 0.67% | 97.3% | 95.2% |
| DDFI (SSIM 0.999 + max diff 40), default | 2.49% | 1.44% | 96.5% | 50.8% |
| RIFE-ncnn skip (PSNR 512x512), default | 0.63% | 3.06% | 95.3% | 50.3% |
| VDecimate / TDecimate block metric, default | 3.14% | 0.13% | 94.6% | 91.6% |
| TAS MSE @224, tuned (0.69) | 4.86% | 0.15% | 94.3% | 89.8% |
| SSIM, half resolution luma, default | 4.64% | 0.37% | 94.2% | 50.9% |
| RIFE static test (SSIM 32x32), tuned (0.9996) | 5.55% | 1.06% | 94.0% | 74.7% |
| TAS `block`, default | 6.67% | 0.02% | 93.0% | 92.5% |
| Eisai Lab classifier (Chen et al. 2022), tuned (1.322) | 5.65% | 0.98% | 92.8% | 92.7% |
| PSNR, tuned (47.45) | 6.93% | 0.13% | 92.3% | 86.3% |
| MSE, tuned (1.17) | 6.93% | 0.13% | 92.3% | 86.3% |
| Flowframes fuzz, tuned (0.4241) | 6.93% | 0.13% | 92.3% | 86.3% |
| RIFE-ncnn skip (PSNR 512x512), tuned (49.25) | 7.22% | 0.09% | 92.2% | 86.1% |
| max pixel difference, tuned (30) | 6.23% | 2.97% | 92.1% | 90.7% |
| FFmpeg mpdecimate, default | 8.26% | 0.05% | 88.3% | 85.4% |
| TAS SSIM 0.965 @224 + pixel guard 40, default | 9.96% | 1.14% | 88.1% | 85.9% |
| max pixel difference, default | 10.27% | 1.14% | 87.7% | 85.6% |
| TAS SSIM @224, tuned (0.9969) | 10.78% | 0.19% | 87.3% | 63.0% |
| mpdecimate, hi test only, default | 8.95% | 0.05% | 87.2% | 84.0% |
| Eisai Lab classifier (Chen et al. 2022), default | 11.48% | 0.24% | 86.0% | 85.9% |
| SSIM, half resolution luma, tuned (0.9972) | 13.13% | 0.06% | 85.8% | 58.3% |
| FFmpeg freezedetect, tuned (0.0009831) | 15.71% | 0.13% | 83.7% | 65.6% |
| mean absolute difference, tuned (0.4407) | 15.89% | 0.13% | 83.5% | 65.9% |
| FFmpeg freezedetect, default | 15.88% | 0.12% | 83.5% | 66.5% |
| histogram correlation, tuned (1) | 17.18% | 4.95% | 81.7% | 70.9% |
| SSIM, full resolution, tuned (0.9948) | 18.86% | 0.11% | 80.5% | 53.2% |
| PSNR, default | 20.09% | 0.03% | 78.9% | 76.6% |
| RIFE static test (SSIM 32x32), default | 24.29% | 0.02% | 74.1% | 70.2% |
| MSE, default | 25.08% | 0.01% | 73.3% | 71.1% |
| mean absolute difference, default | 28.46% | 0.05% | 70.7% | 69.2% |
| Flowframes fuzz, default | 36.10% | 0.00% | 62.3% | 59.8% |
| dHash distance, default | 42.12% | 1.48% | 57.0% | 57.0% |
| dHash distance, tuned (0) | 42.12% | 1.48% | 57.0% | 57.0% |
| TAS MSE @224, default | 41.53% | 0.00% | 56.9% | 54.1% |
| pHash distance, default | 46.29% | 0.94% | 53.5% | 53.5% |
| pHash distance, tuned (0) | 46.29% | 0.94% | 53.5% | 53.5% |
| TAS SSIM @224, default | 45.63% | 0.00% | 53.1% | 50.7% |
| SSIM, full resolution, default | 54.62% | 0.00% | 44.9% | 44.8% |
| histogram correlation, default | 60.38% | 0.19% | 39.0% | 39.0% |

## Per tier

Each cell: real changes kept % / duplicates detected %.

| Method | clean | high | medium | low | very low |
|---|---|---|---|---|---|
| **DedupNet v3** | 99.88 / 100.00 | 99.83 / 99.96 | 99.77 / 99.80 | 99.63 / 99.61 | 99.32 / 99.02 |
| DedupNet v1 | 99.72 / 100.00 | 99.67 / 99.92 | 99.65 / 99.52 | 99.53 / 99.58 | 99.35 / 98.42 |
| DedupNet v2 | 99.73 / 100.00 | 99.60 / 99.97 | 99.39 / 99.74 | 99.22 / 99.71 | 99.05 / 99.03 |
| DedupNet v2, reference = last kept frame | 99.80 / 99.99 | 99.69 / 99.94 | 99.49 / 99.61 | 99.32 / 99.18 | 99.23 / 98.76 |
| **DedupNet v3**, reference = last kept frame | 99.90 / 99.98 | 99.86 / 99.90 | 99.81 / 99.73 | 99.67 / 99.01 | 99.43 / 98.48 |
| DedupNet v1, reference = last kept frame | 99.77 / 100.00 | 99.74 / 99.89 | 99.73 / 99.39 | 99.58 / 98.92 | 99.46 / 97.76 |
| TAS `block`, tuned (2.456) | 99.14 / 100.00 | 98.87 / 99.96 | 98.79 / 99.83 | 98.47 / 99.80 | 98.46 / 99.00 |
| mpdecimate, hi test only, tuned (347.9) | 99.22 / 99.98 | 99.22 / 99.51 | 98.62 / 98.74 | 97.62 / 99.55 | 96.25 / 99.36 |
| VDecimate / TDecimate block metric, tuned (0.8132) | 99.76 / 99.98 | 99.61 / 99.27 | 98.90 / 98.95 | 97.28 / 99.77 | 95.24 / 99.49 |
| DDFI (SSIM 0.999 + max diff 40), default | 99.46 / 50.82 | 98.62 / 97.82 | 97.43 / 98.37 | 96.49 / 99.48 | 95.36 / 99.37 |
| RIFE-ncnn skip (PSNR 512x512), default | 99.85 / 50.31 | 99.57 / 95.33 | 99.39 / 96.33 | 99.16 / 99.14 | 99.02 / 98.83 |
| VDecimate / TDecimate block metric, default | 98.78 / 100.00 | 98.55 / 99.90 | 97.44 / 99.84 | 94.60 / 99.86 | 91.62 / 99.66 |
| TAS MSE @224, tuned (0.69) | 97.72 / 89.83 | 95.93 / 99.86 | 95.17 / 99.83 | 94.32 / 99.86 | 93.76 / 99.84 |
| SSIM, half resolution luma, default | 98.67 / 50.90 | 96.66 / 99.45 | 95.20 / 99.58 | 94.22 / 99.86 | 93.02 / 99.71 |
| RIFE static test (SSIM 32x32), tuned (0.9996) | 96.76 / 74.68 | 94.95 / 98.65 | 94.40 / 98.72 | 93.99 / 99.44 | 92.71 / 99.62 |
| TAS `block`, default | 94.09 / 100.00 | 93.64 / 100.00 | 93.32 / 99.99 | 93.03 / 99.96 | 92.50 / 99.70 |
| Eisai Lab classifier (Chen et al. 2022), tuned (1.322) | 97.40 / 99.64 | 96.14 / 98.69 | 94.05 / 98.99 | 92.84 / 99.37 | 92.70 / 98.57 |
| PSNR, tuned (47.45) | 96.49 / 86.30 | 93.70 / 99.87 | 93.18 / 99.87 | 92.33 / 99.86 | 91.73 / 99.85 |
| MSE, tuned (1.17) | 96.49 / 86.30 | 93.70 / 99.87 | 93.18 / 99.87 | 92.33 / 99.86 | 91.73 / 99.85 |
| Flowframes fuzz, tuned (0.4241) | 96.49 / 86.30 | 93.70 / 99.87 | 93.18 / 99.87 | 92.33 / 99.86 | 91.73 / 99.85 |
| RIFE-ncnn skip (PSNR 512x512), tuned (49.25) | 96.15 / 86.10 | 93.26 / 99.94 | 92.87 / 99.91 | 92.20 / 99.86 | 91.62 / 99.85 |
| max pixel difference, tuned (30) | 95.59 / 98.99 | 94.97 / 95.64 | 94.24 / 96.75 | 92.09 / 98.69 | 90.68 / 99.04 |
| FFmpeg mpdecimate, default | 94.77 / 100.00 | 94.52 / 100.00 | 92.38 / 99.93 | 88.33 / 99.92 | 85.39 / 99.84 |
| TAS SSIM 0.965 @224 + pixel guard 40, default | 92.35 / 99.73 | 91.68 / 98.35 | 90.38 / 98.67 | 88.05 / 99.55 | 85.85 / 99.48 |
| max pixel difference, default | 92.02 / 99.73 | 91.37 / 98.35 | 90.09 / 98.67 | 87.73 / 99.55 | 85.59 / 99.48 |
| TAS SSIM @224, tuned (0.9969) | 95.63 / 63.03 | 90.90 / 99.78 | 89.41 / 99.80 | 87.34 / 99.84 | 84.40 / 99.89 |
| mpdecimate, hi test only, default | 94.32 / 100.00 | 94.06 / 100.00 | 91.89 / 99.93 | 87.20 / 99.93 | 83.96 / 99.84 |
| Eisai Lab classifier (Chen et al. 2022), default | 92.79 / 99.97 | 91.00 / 99.71 | 88.55 / 99.74 | 86.01 / 99.84 | 85.88 / 99.66 |
| SSIM, half resolution luma, tuned (0.9972) | 94.37 / 58.30 | 87.53 / 99.99 | 87.26 / 99.94 | 85.82 / 99.88 | 82.71 / 99.95 |
| FFmpeg freezedetect, tuned (0.0009831) | 91.87 / 65.59 | 84.48 / 99.87 | 84.73 / 99.89 | 83.68 / 99.86 | 82.60 / 99.93 |
| mean absolute difference, tuned (0.4407) | 91.75 / 65.85 | 84.28 / 99.87 | 84.53 / 99.87 | 83.53 / 99.86 | 82.50 / 99.95 |
| FFmpeg freezedetect, default | 91.70 / 66.46 | 84.31 / 99.88 | 84.58 / 99.89 | 83.46 / 99.86 | 82.41 / 99.93 |
| histogram correlation, tuned (1) | 86.41 / 70.92 | 81.71 / 92.66 | 82.79 / 95.03 | 83.96 / 97.47 | 85.56 / 97.76 |
| SSIM, full resolution, tuned (0.9948) | 91.21 / 53.24 | 81.18 / 99.89 | 81.78 / 99.93 | 80.46 / 99.86 | 78.56 / 99.93 |
| PSNR, default | 82.04 / 100.00 | 80.74 / 100.00 | 80.11 / 99.99 | 78.89 / 99.93 | 76.55 / 99.97 |
| RIFE static test (SSIM 32x32), default | 79.22 / 97.81 | 77.24 / 99.98 | 75.74 / 99.98 | 74.15 / 100.00 | 70.24 / 99.97 |
| MSE, default | 77.15 / 100.00 | 76.15 / 100.00 | 75.33 / 100.00 | 73.28 / 99.97 | 71.12 / 99.99 |
| mean absolute difference, default | 78.22 / 99.87 | 72.07 / 100.00 | 71.87 / 99.96 | 70.69 / 99.89 | 69.25 / 99.99 |
| Flowframes fuzz, default | 65.43 / 100.00 | 65.13 / 100.00 | 64.25 / 100.00 | 62.33 / 100.00 | 59.84 / 99.99 |
| dHash distance, default | 59.66 / 94.31 | 58.39 / 98.29 | 58.20 / 98.03 | 57.05 / 99.25 | 57.28 / 99.32 |
| dHash distance, tuned (0) | 59.66 / 94.31 | 58.39 / 98.29 | 58.20 / 98.03 | 57.05 / 99.25 | 57.28 / 99.32 |
| TAS MSE @224, default | 60.09 / 100.00 | 59.86 / 100.00 | 58.65 / 100.00 | 56.91 / 100.00 | 54.10 / 100.00 |
| pHash distance, default | 53.74 / 97.99 | 53.49 / 99.13 | 53.84 / 98.50 | 53.80 / 99.55 | 54.50 / 99.34 |
| pHash distance, tuned (0) | 53.74 / 97.99 | 53.49 / 99.13 | 53.84 / 98.50 | 53.80 / 99.55 | 54.50 / 99.34 |
| TAS SSIM @224, default | 56.59 / 100.00 | 55.27 / 100.00 | 54.72 / 100.00 | 53.10 / 100.00 | 50.68 / 100.00 |
| SSIM, full resolution, default | 47.95 / 100.00 | 44.88 / 100.00 | 45.47 / 100.00 | 45.79 / 100.00 | 44.76 / 100.00 |
| histogram correlation, default | 39.54 / 99.28 | 39.23 / 99.73 | 39.03 / 99.84 | 40.59 / 99.85 | 43.09 / 99.81 |

Tiers: clean = high-bitrate encode of a noise-free master (with and without dither); high = YouTube 1080p (H.264 / VP9 / AV1) and x264 CRF 18;
medium = YouTube 720p, x264 CRF 26, x265 CRF 30; low = YouTube 480p, x264 720p CRF 30, SVT-AV1 720p CRF 45; very low = YouTube 360p, x264 480p CRF 34.

## Second test set (DedupNet only)

49 segments from 17 videos of 11 further shows that none of the versions was trained, calibrated or tuned on: 392 encodes, 141,120 frame pairs, YouTube
downloads and re-encodes only, so there is no clean tier.

| Model | high | medium | low | very low | worst of high, medium, low |
|---|---|---|---|---|---|
| **DedupNet v3**, reference = last kept frame | 99.08 / 99.77 | 98.60 / 99.67 | 98.64 / 99.48 | 98.84 / 99.29 | 98.6 |
| **DedupNet v3**, reference = previous frame | 99.09 / 99.91 | 98.62 / 99.89 | 98.62 / 99.78 | 98.82 / 99.66 | 98.6 |
| DedupNet v2, reference = last kept frame | 99.05 / 99.46 | 98.54 / 99.71 | 98.69 / 99.34 | 98.83 / 99.17 | 98.5 |
| DedupNet v2, reference = previous frame | 99.06 / 99.72 | 98.54 / 99.91 | 98.66 / 99.66 | 98.81 / 99.53 | 98.5 |
| DedupNet v1, reference = last kept frame | 99.41 / 99.72 | 98.89 / 99.60 | 99.00 / 99.34 | 99.11 / 98.69 | 98.9 |
| DedupNet v1, reference = previous frame | 99.42 / 99.88 | 98.84 / 99.89 | 98.99 / 99.72 | 99.05 / 99.41 | 98.8 |

v3 and v2 are level here (1,278 and 1,317 errors in pipeline mode; no difference in any tier is larger than the variation between videos). v1 makes fewer
errors (1,016): it keeps more real changes and misses more duplicates. One video, `B60ungUNroI`, holds 71 % of the changes that v3 drops.

## How certain the differences are

90 % intervals from resampling the 33 videos of the first test set, v3 against v2, pipeline mode, in points: real changes kept clean +0.10 [+0.01, +0.21],
high +0.17 [+0.03, +0.34], medium +0.32 [+0.05, +0.70], low +0.34 [+0.08, +0.73], very low +0.20 [-0.04, +0.54]; duplicates detected -0.01 [-0.04, +0.02],
-0.04 [-0.13, +0.01], +0.12 [-0.05, +0.28], -0.18 [-0.41, +0.06], -0.27 [-0.58, +0.02]. Against the previous frame the pattern is the same, and there the
loss in duplicates in the low tier (-0.11 [-0.22, -0.01]) is larger than the variation between videos.

## Every pair of every test encode (DedupNet v1 and v2, all 80 segments)

v3 was not scored on this set.

1,152,315 frame pairs from 1,585 encodes; 889,454 changed and 162,003 duplicate pairs are scored.

| Model | clean | high | medium | low | very low |
|---|---|---|---|---|---|
| DedupNet v2 | 99.76 / 100.00 | 99.62 / 99.93 | 99.49 / 99.68 | 99.19 / 99.66 | 98.82 / 98.87 |
| DedupNet v2, reference = last kept frame | 99.80 / 99.98 | 99.70 / 99.91 | 99.57 / 99.52 | 99.29 / 99.29 | 99.06 / 98.41 |
| DedupNet v1 | 99.72 / 99.97 | 99.63 / 99.88 | 99.61 / 99.55 | 99.41 / 99.33 | 99.20 / 98.36 |

Source data: `data/meta/test_report_v2.json`, `data/meta/test_report_v1.json`. Baselines are re-implemented in `dedup/baselines.py`.
