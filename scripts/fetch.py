"""Download every useful encode of a video, cut fixed segments (stream copy, original timestamps), drop the full files.

usage: fetch.py plan.jsonl [workers]
plan line: {"id":..., "formats":[format ids], "segments":[[t0,t1],...]}
output: data/seg/<id>/s<k>/<fid>.mkv + data/seg/<id>/meta.json
"""
import json, subprocess, sys, shutil, concurrent.futures as cf
from pathlib import Path
YT = shutil.which("yt-dlp") or "yt-dlp"
ROOT = Path(__file__).resolve().parents[1] / "data"

def one(p):
    vid = p["id"]; seg = ROOT / "seg" / vid; raw = ROOT / "raw" / vid
    if (seg / "meta.json").exists(): return vid, "skip"
    raw.mkdir(parents=True, exist_ok=True)
    import time
    for attempt in range(4):
        have = {f.stem for f in raw.iterdir() if f.suffix in (".mp4", ".webm")}
        miss = [f for f in p["formats"] if f not in have]
        if not miss: break
        r = subprocess.run([YT, "-q", "--no-progress", "--no-warnings", "--js-runtimes", "node", "-f", ",".join(miss), "-o", str(raw / "%(format_id)s.%(ext)s"),
                            "--retries", "5", "-N", "1", "--sleep-requests", "0.5", f"https://www.youtube.com/watch?v={vid}"], capture_output=True, text=True)
        time.sleep(5 * (attempt + 1))
    for f in raw.glob("*.part"): f.unlink()
    got = {f.stem: f for f in raw.iterdir() if f.suffix in (".mp4", ".webm")}
    if not got: shutil.rmtree(raw, ignore_errors=True); return vid, "FAIL " + r.stderr[-200:]
    for k, (t0, t1) in enumerate(p["segments"]):
        d = seg / f"s{k}"; d.mkdir(parents=True, exist_ok=True)
        for fid, f in got.items():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(t0 - 0.5, 0):.3f}", "-i", str(f), "-to", f"{t1 + 1.0:.3f}", "-c", "copy", "-copyts", "-an", str(d / f"{fid}.mkv")], capture_output=True)
    json.dump(dict(id=vid, formats=sorted(got), segments=p["segments"], missing=sorted(set(p["formats"]) - set(got))), open(seg / "meta.json", "w"))
    shutil.rmtree(raw, ignore_errors=True)
    return vid, f"ok {len(got)}/{len(p['formats'])}"

plan = [json.loads(l) for l in open(sys.argv[1])]
with cf.ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 3) as ex:
    for vid, st in ex.map(one, plan): print(vid, st, flush=True)
