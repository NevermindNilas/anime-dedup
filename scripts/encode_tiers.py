"""Controlled re-encodes of a segment (frame-exact: frames are piped, output frame j == segment frame n0+j).

usage: encode_tiers.py <split:test|val|train> [workers]
test/val segments get the fixed benchmark recipes; train segments get 3 random recipes each.
output: data/seg/<id>/s<k>/re_<name>.mkv  (+ recipes recorded in re.json)
"""
import sys, json, random, hashlib, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import av
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path("/mnt/e/anime-dedup")

FIXED = {  # name: (height or None, codec args)
    "x264_1080_crf18": (None, ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]),
    "x264_1080_crf26": (None, ["-c:v", "libx264", "-preset", "medium", "-crf", "26"]),
    "x264_720_crf30": (720, ["-c:v", "libx264", "-preset", "fast", "-crf", "30"]),
    "x265_1080_crf30": (None, ["-c:v", "libx265", "-preset", "fast", "-crf", "30", "-x265-params", "log-level=error"]),
    "x264_480_crf34": (480, ["-c:v", "libx264", "-preset", "veryfast", "-crf", "34"]),
    "svtav1_720_crf45": (720, ["-c:v", "libsvtav1", "-preset", "8", "-crf", "45", "-svtav1-params", "lp=4"]),
}
# "clean" recipes: frames labelled duplicate are replaced by an exact copy of the previous output frame before
# encoding (a noise-free master), then encoded at high quality; optional per-frame dither noise on luma.
CLEAN = {
    "clean_x264_crf14": (0.0, ["-c:v", "libx264", "-preset", "medium", "-crf", "14"]),
    "clean_dither_x264_crf16": (1.0, ["-c:v", "libx264", "-preset", "medium", "-crf", "16"]),
}

def random_recipe(rng):
    codec = rng.choices(["x264", "x265", "svtav1", "vp9"], [0.5, 0.25, 0.15, 0.10])[0]
    h = rng.choices([None, 720, 480], [0.55, 0.3, 0.15])[0]
    gop = rng.choice([24, 48, 120, 240, 300]); bf = rng.choice([0, 2, 3, 5, 8])
    if codec == "x264":
        crf = rng.randint(16, 38); a = ["-c:v", "libx264", "-preset", rng.choice(["veryfast", "fast", "medium", "slow"]), "-crf", str(crf), "-g", str(gop), "-bf", str(min(bf, 5))]
        if rng.random() < 0.4: a += ["-tune", "animation"]
        if rng.random() < 0.15: a += ["-pix_fmt", "yuv420p10le"]
    elif codec == "x265":
        crf = rng.randint(18, 38); a = ["-c:v", "libx265", "-preset", rng.choice(["veryfast", "fast", "medium"]), "-crf", str(crf), "-g", str(gop), "-x265-params", "log-level=error"]
        if rng.random() < 0.3: a += ["-pix_fmt", "yuv420p10le"]
    elif codec == "svtav1":
        crf = rng.randint(24, 55); a = ["-c:v", "libsvtav1", "-preset", str(rng.choice([6, 8, 10])), "-crf", str(crf), "-g", str(gop), "-svtav1-params", "lp=4"]
    else:
        crf = rng.randint(28, 55); a = ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(crf), "-cpu-used", "5", "-row-mt", "1", "-g", str(gop)]
    return f"{codec}_{h or 'src'}_crf{crf}_g{gop}", (h, a), dict(codec=codec, h=h, crf=crf, gop=gop, scale=rng.choice(["bicubic", "bilinear", "lanczos", "area"]))

def best_source(seg):
    files = {f.stem: f for f in seg.glob("*.mkv") if not f.stem.startswith("re_")}
    for fid in ("313", "401", "271", "400", "248", "399", "137", "247", "398", "136"):
        if fid in files: return files[fid]
    return None

def encode(seg, name, h, args, scale="bicubic", clean=False, dither=0.0):
    out = seg / f"re_{name}.mkv"
    if out.exists() and out.stat().st_size > 1000: return "skip"
    meta = json.load(open(seg.parent / "meta.json")); t0, t1 = meta["segments"][int(seg.name[1:])]
    src = best_source(seg)
    c = av.open(str(src)); s = c.streams.video[0]; s.codec_context.thread_type = "AUTO"; s.codec_context.thread_count = 4
    fps = s.average_rate; W, H = s.codec_context.width, s.codec_context.height
    n0, n1 = int(round(t0 * float(fps))), int(round(t1 * float(fps)))
    vf = []
    if H > 1080: vf.append(f"scale=-2:1080:flags=bicubic")
    if h and h < min(H, 1080): vf.append(f"scale=-2:{h}:flags={scale}")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
    if vf: cmd += ["-vf", ",".join(vf)]
    if "-pix_fmt" not in args: cmd += ["-pix_fmt", "yuv420p"]
    cmd += args + ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-threads", "6", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    tb = float(s.time_base); cnt = 0
    strength = {}
    if clean:
        import numpy as np
        from dedup.data import load_cells
        from dedup.labels import effective, T_LO
        idx, cells = load_cells(seg)
        st = effective(np.asarray(cells, dtype=np.float32)).reshape(len(idx), -1).max(1)
        strength = {int(n): float(v) for n, v in zip(idx, st)}
        rs = np.random.default_rng(abs(hash(str(seg))) % (2 ** 31))
    last = None
    for f in c.decode(s):
        n = int(round(f.pts * tb * float(fps)))
        if n < n0: continue
        if n >= n1: break
        arr = f.to_ndarray(format="yuv420p")
        if clean:
            if last is not None and strength.get(n, 1e9) < T_LO: arr = last
            last = arr
            if dither > 0:
                arr = arr.copy(); y = arr[:H].astype(np.float32) + rs.normal(0, dither, (H, W)).astype(np.float32)
                arr[:H] = np.clip(np.rint(y), 0, 255).astype(np.uint8)
        p.stdin.write(arr.tobytes()); cnt += 1
    p.stdin.close(); err = p.stderr.read().decode()[-300:]; p.wait(); c.close()
    if p.returncode == 0 and cnt != n1 - n0:
        out.unlink(missing_ok=True); return f"FAIL frame count {cnt} != {n1 - n0}"
    return f"ok {cnt}" if p.returncode == 0 else f"FAIL {err}"

def job(seg, split):
    rj = seg / "re.json"; rec = json.load(open(rj)) if rj.exists() else {}
    res = []
    cl = []
    if split in ("test", "val"):
        todo = [(n, h, a, "bicubic", None) for n, (h, a) in FIXED.items()]
        cl = [(n, d, a, dict(fixed=True, clean=True, dither=d)) for n, (d, a) in CLEAN.items()]
    else:
        rng = random.Random(int(hashlib.md5(str(seg).encode()).hexdigest()[:8], 16)); todo = []
        for _ in range(3):
            n, (h, a), info = random_recipe(rng); todo.append((n, h, a, info["scale"], info))
        d = rng.choice([0.0, 0.0, 0.6, 1.0, 1.6]); crf = rng.randint(8, 20); ten = rng.random() < 0.3
        cl = [(f"clean_d{d}_crf{crf}{'_10b' if ten else ''}", d, ["-c:v", "libx264", "-preset", rng.choice(["fast", "medium"]), "-crf", str(crf), "-g", str(rng.choice([24, 120, 250]))] + (["-pix_fmt", "yuv420p10le"] if ten else []), dict(clean=True, dither=d, crf=crf))]
    for n, h, a, sc, info in todo:
        r = encode(seg, n, h, a, sc); res.append(f"{n}:{r}")
        if r.startswith("ok") or r == "skip": rec[n] = info or dict(fixed=True)
    for n, d, a, info in cl:
        r = encode(seg, n, None, a, clean=True, dither=d); res.append(f"{n}:{r}")
        if r.startswith("ok") or r == "skip": rec[n] = info
    json.dump(rec, open(rj, "w"))
    return f"{seg} " + " ".join(res)

split = sys.argv[1]; vids = json.load(open(ROOT / "data/meta/videos.json"))
segs = [s for v in vids if v["split"] == split for s in sorted((ROOT / "data/seg" / v["id"]).glob("s*")) if (s / "consensus.npz").exists()]
with ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as ex:
    for r in ex.map(lambda s: job(s, split), segs): print(r, flush=True)
