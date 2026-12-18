"""Write COMPARISON.md from the test reports (data/meta/test_report_v2.json, test_report_v1.json)."""
import json
rows = json.load(open("data/meta/test_report_v2.json"))
v1 = [dict(x, method="v1_" + x["method"]) for x in json.load(open("data/meta/test_report_v1.json")) if x["method"] in ("logit", "chain") and x["mode"] == "default"]
rows += v1
tiers = ["clean", "high", "medium", "low", "verylow"]
LAB = {"logit": "**DedupNet v2**", "chain": "**DedupNet v2**, reference = last kept frame", "v1_logit": "DedupNet v1", "v1_chain": "DedupNet v1, reference = last kept frame",
       "tas_block": "TAS `block`", "vdecimate_pct": "VDecimate / TDecimate block metric",
       "mpdecimate": "FFmpeg mpdecimate", "mpdecimate_max_sad": "mpdecimate, hi test only", "eisai_lab": "Eisai Lab classifier (Chen et al. 2022)", "ddfi": "DDFI (SSIM 0.999 + max diff 40)",
       "tas_ssim224_guard40": "TAS SSIM 0.965 @224 + pixel guard 40", "tas_ssim224": "TAS SSIM @224", "tas_mse224": "TAS MSE @224", "ssim_full": "SSIM, full resolution",
       "ssim_half_luma": "SSIM, half resolution luma", "psnr_full": "PSNR", "mse_full": "MSE", "mad_full": "mean absolute difference", "max_pixel_diff": "max pixel difference",
       "rife_ssim32": "RIFE static test (SSIM 32x32)", "rife_ncnn_psnr512": "RIFE-ncnn skip (PSNR 512x512)", "freezedetect_mafd": "FFmpeg freezedetect", "flowframes_fuzz": "Flowframes fuzz",
       "phash_dist": "pHash distance", "dhash_dist": "dHash distance", "hist_corr": "histogram correlation"}
OURS = ("logit", "chain", "v1_logit", "v1_chain")
def stats(m, mode):
    r = {x["tier"]: x for x in rows if x["method"] == m and x["mode"] == mode}
    if not r: return None
    ts = ("high", "medium", "low")
    return dict(r=r, miss=sum(1 - r[t]["keep"] for t in ts) / 3 * 100, fa=sum(1 - r[t]["dup"] for t in ts) / 3 * 100, worst=min(min(r[t]["keep"], r[t]["dup"]) for t in ts) * 100,
                worst5=min(min(r[t]["keep"], r[t]["dup"]) for t in tiers) * 100, thr=r["high"]["thr"])
ent = []
for m in LAB:
    for mode in ("default", "tuned"):
        if m in OURS and mode == "tuned": continue
        if mode == "tuned" and m in ("ddfi", "tas_ssim224_guard40", "mpdecimate"): continue      # binary rules have no threshold to tune
        s = stats(m, mode)
        if s is None: continue
        ent.append((LAB[m] + ("" if m in OURS else (", default" if mode == "default" else f", tuned ({s['thr']:.4g})")), s))
ent.sort(key=lambda e: -e[1]["worst"])
o = ["# DedupNet vs existing duplicate-frame detectors", "",
     "Held-out test set: 25 shows never seen in training or validation, 80 thirty-second segments from 35 videos. Every method is scored on the same",
     "frame pairs (360-pair windows, two encodes per tier per segment: 288,000 pairs, about 44k changed and 8-10k duplicate per tier) with",
     "one fixed threshold. \"default\" is the method's own default; \"tuned\" is one threshold per method fitted on the validation split.",
     "5-11 % of pairs (changes too faint to label reliably) are excluded for every method.", "",
     "DedupNet takes two frames. \"reference = last kept frame\" is pipeline mode: each frame is compared with the last frame that was kept,",
     "as TheAnimeScripter's detectors do; the other rows compare each frame with the one before it.", "",
     "## Summary", "",
     "Error rates averaged over the high, medium and low tiers. Worst tier = lowest of (real changes kept, duplicates detected).", "",
     "| Method | Real changes dropped | Duplicates missed | Worst of high / medium / low | Worst of all five tiers |", "|---|---|---|---|---|"]
for name, s in ent: o.append(f"| {name} | {s['miss']:.2f}% | {s['fa']:.2f}% | {s['worst']:.1f}% | {s['worst5']:.1f}% |")
o += ["", "## Per tier", "", "Each cell: real changes kept % / duplicates detected %.", "",
      "| Method | clean | high | medium | low | very low |", "|---|---|---|---|---|---|"]
for name, s in ent: o.append(f"| {name} | " + " | ".join(f"{100 * s['r'][t]['keep']:.2f} / {100 * s['r'][t]['dup']:.2f}" for t in tiers) + " |")
o += ["", "Tiers: clean = high-bitrate encode of a noise-free master (with and without dither); high = YouTube 1080p (H.264 / VP9 / AV1) and x264 CRF 18;",
      "medium = YouTube 720p, x264 CRF 26, x265 CRF 30; low = YouTube 480p, x264 720p CRF 30, SVT-AV1 720p CRF 45; very low = YouTube 360p, x264 480p CRF 34.", "",
      "## Every pair of every test encode (DedupNet only)", "",
      "1,152,315 frame pairs from 1,585 encodes; 889,454 changed and 162,003 duplicate pairs are scored.", "",
      "| Model | clean | high | medium | low | very low |", "|---|---|---|---|---|---|",
      "| DedupNet v2 | 99.76 / 100.00 | 99.62 / 99.93 | 99.49 / 99.68 | 99.19 / 99.66 | 98.82 / 98.87 |",
      "| DedupNet v2, reference = last kept frame | 99.80 / 99.98 | 99.70 / 99.91 | 99.57 / 99.52 | 99.29 / 99.29 | 99.06 / 98.41 |",
      "| DedupNet v1 | 99.72 / 99.97 | 99.63 / 99.88 | 99.61 / 99.55 | 99.41 / 99.33 | 99.20 / 98.36 |", "",
      "Source data: `data/meta/test_report_v2.json`, `data/meta/test_report_v1.json`. Baselines are re-implemented in `dedup/baselines.py`."]
open("COMPARISON.md", "w").write("\n".join(o) + "\n"); print("\n".join(o[14:22]))
