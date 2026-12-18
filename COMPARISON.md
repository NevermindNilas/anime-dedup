# DedupNet vs existing duplicate-frame detectors

Held-out test set: 25 shows never seen in training or validation, 80 thirty-second segments from 35 videos. Every method is scored on the same
frame pairs (360-pair windows, two encodes per tier per segment: 288,000 pairs, about 44k changed and 8-10k duplicate per tier) with
one fixed threshold. "default" is the method's own default; "tuned" is one threshold per method fitted on the validation split.
5-11 % of pairs (changes too faint to label reliably) are excluded for every method.

DedupNet takes two frames. "reference = last kept frame" is pipeline mode: each frame is compared with the last frame that was kept,
as TheAnimeScripter's detectors do; the other rows compare each frame with the one before it.

## Summary

Error rates averaged over the high, medium and low tiers. Worst tier = lowest of (real changes kept, duplicates detected).

| Method | Real changes dropped | Duplicates missed | Worst of high / medium / low | Worst of all five tiers |
|---|---|---|---|---|
| DedupNet v1 | 0.37% | 0.32% | 99.5% | 98.4% |
| **DedupNet v2** | 0.59% | 0.19% | 99.2% | 98.9% |
| **DedupNet v2**, reference = last kept frame | 0.49% | 0.41% | 99.2% | 98.8% |
| DedupNet v1, reference = last kept frame | 0.31% | 0.59% | 98.9% | 97.8% |
| TAS `block`, tuned (2.456) | 1.45% | 0.15% | 98.2% | 98.2% |
| mpdecimate, hi test only, tuned (347.9) | 1.69% | 0.76% | 97.2% | 96.0% |
| VDecimate / TDecimate block metric, tuned (0.8132) | 1.52% | 0.69% | 97.0% | 95.0% |
| DDFI (SSIM 0.999 + max diff 40), default | 2.64% | 1.47% | 96.2% | 50.8% |
| RIFE-ncnn skip (PSNR 512x512), default | 0.60% | 3.07% | 95.3% | 50.3% |
| VDecimate / TDecimate block metric, default | 3.36% | 0.14% | 94.2% | 91.3% |
| SSIM, half resolution luma, default | 4.75% | 0.38% | 93.9% | 50.9% |
| TAS MSE @224, tuned (0.69) | 5.31% | 0.16% | 93.9% | 90.1% |
| RIFE static test (SSIM 32x32), tuned (0.9996) | 5.75% | 1.05% | 93.8% | 74.6% |
| TAS `block`, default | 7.12% | 0.02% | 92.6% | 92.2% |
| Eisai Lab classifier (Chen et al. 2022), tuned (1.322) | 6.03% | 1.01% | 92.5% | 92.5% |
| PSNR, tuned (47.45) | 7.34% | 0.14% | 91.9% | 86.7% |
| MSE, tuned (1.17) | 7.34% | 0.14% | 91.9% | 86.7% |
| max pixel difference, tuned (30) | 6.37% | 3.01% | 91.9% | 90.7% |
| Flowframes fuzz, tuned (0.4241) | 7.34% | 0.14% | 91.9% | 86.7% |
| RIFE-ncnn skip (PSNR 512x512), tuned (49.25) | 7.62% | 0.09% | 91.8% | 86.5% |
| FFmpeg mpdecimate, default | 8.65% | 0.05% | 88.0% | 85.2% |
| TAS SSIM 0.965 @224 + pixel guard 40, default | 10.17% | 1.17% | 87.9% | 85.8% |
| max pixel difference, default | 10.47% | 1.17% | 87.6% | 85.6% |
| TAS SSIM @224, tuned (0.9969) | 11.13% | 0.20% | 87.0% | 63.4% |
| mpdecimate, hi test only, default | 9.32% | 0.05% | 87.0% | 83.8% |
| Eisai Lab classifier (Chen et al. 2022), default | 11.78% | 0.26% | 85.8% | 85.6% |
| SSIM, half resolution luma, tuned (0.9972) | 13.43% | 0.07% | 85.5% | 58.6% |
| FFmpeg freezedetect, tuned (0.0009831) | 16.28% | 0.13% | 83.1% | 66.0% |
| mean absolute difference, tuned (0.4407) | 16.50% | 0.13% | 82.9% | 66.2% |
| FFmpeg freezedetect, default | 16.47% | 0.12% | 82.9% | 66.8% |
| histogram correlation, tuned (1) | 17.43% | 5.11% | 81.7% | 70.9% |
| SSIM, full resolution, tuned (0.9948) | 19.23% | 0.11% | 80.2% | 53.4% |
| PSNR, default | 20.16% | 0.03% | 78.8% | 76.2% |
| RIFE static test (SSIM 32x32), default | 24.47% | 0.02% | 74.0% | 70.1% |
| MSE, default | 25.29% | 0.01% | 73.1% | 70.9% |
| mean absolute difference, default | 29.15% | 0.05% | 70.0% | 68.6% |
| Flowframes fuzz, default | 36.46% | 0.00% | 62.0% | 59.6% |
| dHash distance, default | 42.23% | 1.47% | 56.9% | 56.9% |
| dHash distance, tuned (0) | 42.23% | 1.47% | 56.9% | 56.9% |
| TAS MSE @224, default | 41.77% | 0.00% | 56.7% | 54.0% |
| pHash distance, default | 46.40% | 0.97% | 53.4% | 53.4% |
| pHash distance, tuned (0) | 46.40% | 0.97% | 53.4% | 53.4% |
| TAS SSIM @224, default | 45.81% | 0.00% | 53.0% | 50.6% |
| SSIM, full resolution, default | 54.73% | 0.00% | 44.7% | 44.6% |
| histogram correlation, default | 60.49% | 0.23% | 38.9% | 38.9% |

## Per tier

Each cell: real changes kept % / duplicates detected %.

| Method | clean | high | medium | low | very low |
|---|---|---|---|---|---|
| DedupNet v1 | 99.73 / 100.00 | 99.68 / 99.92 | 99.67 / 99.54 | 99.55 / 99.57 | 99.37 / 98.44 |
| **DedupNet v2** | 99.74 / 100.00 | 99.61 / 99.97 | 99.41 / 99.75 | 99.23 / 99.72 | 98.95 / 99.06 |
| **DedupNet v2**, reference = last kept frame | 99.80 / 99.99 | 99.70 / 99.95 | 99.50 / 99.62 | 99.33 / 99.20 | 99.17 / 98.80 |
| DedupNet v1, reference = last kept frame | 99.77 / 100.00 | 99.75 / 99.89 | 99.74 / 99.41 | 99.59 / 98.93 | 99.47 / 97.79 |
| TAS `block`, tuned (2.456) | 99.15 / 100.00 | 98.81 / 99.96 | 98.62 / 99.81 | 98.20 / 99.79 | 98.28 / 99.02 |
| mpdecimate, hi test only, tuned (347.9) | 99.22 / 99.98 | 99.22 / 99.43 | 98.50 / 98.77 | 97.21 / 99.53 | 95.97 / 99.30 |
| VDecimate / TDecimate block metric, tuned (0.8132) | 99.77 / 99.97 | 99.62 / 99.25 | 98.80 / 98.93 | 97.03 / 99.75 | 94.97 / 99.51 |
| DDFI (SSIM 0.999 + max diff 40), default | 99.44 / 50.81 | 98.59 / 97.79 | 97.27 / 98.35 | 96.21 / 99.45 | 95.18 / 99.34 |
| RIFE-ncnn skip (PSNR 512x512), default | 99.85 / 50.30 | 99.58 / 95.30 | 99.41 / 96.33 | 99.19 / 99.15 | 99.05 / 98.84 |
| VDecimate / TDecimate block metric, default | 98.79 / 100.00 | 98.53 / 99.90 | 97.20 / 99.85 | 94.17 / 99.84 | 91.31 / 99.67 |
| SSIM, half resolution luma, default | 98.69 / 50.89 | 96.70 / 99.45 | 95.11 / 99.57 | 93.93 / 99.84 | 92.73 / 99.71 |
| TAS MSE @224, tuned (0.69) | 97.51 / 90.11 | 95.47 / 99.85 | 94.70 / 99.81 | 93.90 / 99.86 | 93.35 / 99.84 |
| RIFE static test (SSIM 32x32), tuned (0.9996) | 96.70 / 74.64 | 94.78 / 98.68 | 94.17 / 98.74 | 93.81 / 99.42 | 92.53 / 99.62 |
| TAS `block`, default | 93.60 / 100.00 | 93.17 / 100.00 | 92.86 / 99.99 | 92.60 / 99.96 | 92.17 / 99.71 |
| Eisai Lab classifier (Chen et al. 2022), tuned (1.322) | 97.08 / 99.63 | 95.75 / 98.64 | 93.70 / 98.97 | 92.47 / 99.36 | 92.53 / 98.57 |
| PSNR, tuned (47.45) | 96.29 / 86.67 | 93.28 / 99.86 | 92.77 / 99.87 | 91.94 / 99.86 | 91.36 / 99.85 |
| MSE, tuned (1.17) | 96.29 / 86.67 | 93.28 / 99.86 | 92.77 / 99.87 | 91.94 / 99.86 | 91.36 / 99.85 |
| max pixel difference, tuned (30) | 95.51 / 98.97 | 94.84 / 95.53 | 94.09 / 96.74 | 91.94 / 98.70 | 90.68 / 99.04 |
| Flowframes fuzz, tuned (0.4241) | 96.29 / 86.67 | 93.28 / 99.86 | 92.77 / 99.87 | 91.94 / 99.86 | 91.36 / 99.85 |
| RIFE-ncnn skip (PSNR 512x512), tuned (49.25) | 95.95 / 86.52 | 92.85 / 99.94 | 92.48 / 99.92 | 91.81 / 99.87 | 91.25 / 99.85 |
| FFmpeg mpdecimate, default | 94.27 / 100.00 | 94.03 / 100.00 | 91.97 / 99.93 | 88.04 / 99.91 | 85.20 / 99.84 |
| TAS SSIM 0.965 @224 + pixel guard 40, default | 92.07 / 99.74 | 91.40 / 98.32 | 90.19 / 98.64 | 87.90 / 99.54 | 85.84 / 99.46 |
| max pixel difference, default | 91.74 / 99.74 | 91.10 / 98.32 | 89.91 / 98.64 | 87.58 / 99.54 | 85.58 / 99.46 |
| TAS SSIM @224, tuned (0.9969) | 95.47 / 63.35 | 90.54 / 99.77 | 89.04 / 99.81 | 87.05 / 99.82 | 84.06 / 99.89 |
| mpdecimate, hi test only, default | 93.84 / 100.00 | 93.59 / 100.00 | 91.49 / 99.93 | 86.96 / 99.92 | 83.83 / 99.84 |
| Eisai Lab classifier (Chen et al. 2022), default | 92.37 / 99.97 | 90.64 / 99.68 | 88.26 / 99.73 | 85.77 / 99.83 | 85.58 / 99.64 |
| SSIM, half resolution luma, tuned (0.9972) | 94.20 / 58.61 | 87.21 / 99.98 | 86.94 / 99.94 | 85.55 / 99.88 | 82.34 / 99.95 |
| FFmpeg freezedetect, tuned (0.0009831) | 91.64 / 65.99 | 83.92 / 99.86 | 84.12 / 99.89 | 83.11 / 99.87 | 82.03 / 99.93 |
| mean absolute difference, tuned (0.4407) | 91.48 / 66.24 | 83.69 / 99.86 | 83.90 / 99.87 | 82.92 / 99.87 | 81.88 / 99.95 |
| FFmpeg freezedetect, default | 91.46 / 66.85 | 83.74 / 99.87 | 83.96 / 99.89 | 82.88 / 99.87 | 81.82 / 99.93 |
| histogram correlation, tuned (1) | 86.30 / 70.91 | 81.70 / 92.30 | 82.44 / 95.05 | 83.57 / 97.33 | 84.95 / 97.82 |
| SSIM, full resolution, tuned (0.9948) | 91.10 / 53.44 | 80.83 / 99.88 | 81.31 / 99.93 | 80.16 / 99.87 | 78.04 / 99.93 |
| PSNR, default | 81.89 / 100.00 | 80.63 / 100.00 | 80.03 / 99.99 | 78.85 / 99.93 | 76.17 / 99.97 |
| RIFE static test (SSIM 32x32), default | 79.12 / 97.87 | 77.03 / 99.98 | 75.57 / 99.98 | 73.98 / 99.99 | 70.08 / 99.97 |
| MSE, default | 76.93 / 100.00 | 75.87 / 100.00 | 75.12 / 100.00 | 73.13 / 99.97 | 70.87 / 99.99 |
| mean absolute difference, default | 77.63 / 99.87 | 71.36 / 100.00 | 71.16 / 99.96 | 70.03 / 99.89 | 68.62 / 99.99 |
| Flowframes fuzz, default | 65.02 / 100.00 | 64.73 / 100.00 | 63.88 / 100.00 | 62.03 / 100.00 | 59.57 / 99.99 |
| dHash distance, default | 59.60 / 94.33 | 58.27 / 98.24 | 58.16 / 98.08 | 56.90 / 99.26 | 57.09 / 99.30 |
| dHash distance, tuned (0) | 59.60 / 94.33 | 58.27 / 98.24 | 58.16 / 98.08 | 56.90 / 99.26 | 57.09 / 99.30 |
| TAS MSE @224, default | 59.82 / 100.00 | 59.59 / 100.00 | 58.38 / 100.00 | 56.70 / 100.00 | 53.97 / 100.00 |
| pHash distance, default | 53.63 / 98.02 | 53.40 / 99.08 | 53.71 / 98.47 | 53.68 / 99.55 | 54.36 / 99.37 |
| pHash distance, tuned (0) | 53.63 / 98.02 | 53.40 / 99.08 | 53.71 / 98.47 | 53.68 / 99.55 | 54.36 / 99.37 |
| TAS SSIM @224, default | 56.40 / 100.00 | 55.08 / 100.00 | 54.54 / 100.00 | 52.96 / 100.00 | 50.59 / 100.00 |
| SSIM, full resolution, default | 47.79 / 100.00 | 44.74 / 100.00 | 45.32 / 100.00 | 45.74 / 100.00 | 44.62 / 100.00 |
| histogram correlation, default | 39.43 / 99.30 | 39.11 / 99.66 | 38.90 / 99.83 | 40.52 / 99.82 | 42.99 / 99.82 |

Tiers: clean = high-bitrate encode of a noise-free master (with and without dither); high = YouTube 1080p (H.264 / VP9 / AV1) and x264 CRF 18;
medium = YouTube 720p, x264 CRF 26, x265 CRF 30; low = YouTube 480p, x264 720p CRF 30, SVT-AV1 720p CRF 45; very low = YouTube 360p, x264 480p CRF 34.

## Every pair of every test encode (DedupNet only)

1,152,315 frame pairs from 1,585 encodes; 889,454 changed and 162,003 duplicate pairs are scored.

| Model | clean | high | medium | low | very low |
|---|---|---|---|---|---|
| DedupNet v2 | 99.76 / 100.00 | 99.62 / 99.93 | 99.49 / 99.68 | 99.19 / 99.66 | 98.82 / 98.87 |
| DedupNet v2, reference = last kept frame | 99.80 / 99.98 | 99.70 / 99.91 | 99.57 / 99.52 | 99.29 / 99.29 | 99.06 / 98.41 |
| DedupNet v1 | 99.72 / 99.97 | 99.63 / 99.88 | 99.61 / 99.55 | 99.41 / 99.33 | 99.20 / 98.36 |

Source data: `data/meta/test_report_v2.json`, `data/meta/test_report_v1.json`. Baselines are re-implemented in `dedup/baselines.py`.
