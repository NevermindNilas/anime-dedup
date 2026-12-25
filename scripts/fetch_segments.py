"""Fetch only the needed seconds of every encode of a video (bounded HTTP ranges), instead of the whole files.

usage: fetch_segments.py plan.jsonl [parallel videos] [--root data]
plan line: {"id": ..., "k": number of 30 s segments}           segments are placed from the probed duration
       or: {"id": ..., "segments": [[t0, t1], ...]}            fixed segments
output: data/seg/<id>/s<k>/<fid>.mkv + data/seg/<id>/meta.json, the same layout and timestamps as fetch.py

The video host refuses open-ended range requests, which is all ffmpeg can send. A small proxy on 127.0.0.1 turns
each of them into a sequence of bounded requests, so ffmpeg can seek in the remote file and stop early.
"""
import argparse, concurrent.futures as cf, hashlib, http.server, json, random, shutil, subprocess, threading, time
from pathlib import Path

import urllib3

ap = argparse.ArgumentParser()
ap.add_argument("plan"); ap.add_argument("workers", nargs="?", type=int, default=6)
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1] / "data"))
ap.add_argument("--max_h", type=int, default=1080)
args = ap.parse_args()
ROOT = Path(args.root)
YT = shutil.which("yt-dlp") or "yt-dlp"
HTTP = urllib3.PoolManager(num_pools=64, maxsize=32, retries=urllib3.Retry(3, backoff_factor=0.3))
TABLE = {}                                             # key -> (url, headers, size)
ERR = {}                                               # key -> last upstream problem


class Proxy(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        key = self.path.strip("/")
        ent = TABLE.get(key)
        if ent is None:
            self.send_error(404)
            return
        url, hdr, size = ent
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            lo, _, hi = rng[6:].partition("-")
            start = int(lo or 0)
            end = min(int(hi), size - 1) if hi else size - 1
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        pos, step = start, 512 << 10
        try:
            while pos <= end:
                hi = min(pos + step, end + 1) - 1
                r = HTTP.request("GET", url, headers={**hdr, "Range": f"bytes={pos}-{hi}"}, timeout=20)
                if r.status not in (200, 206) or not r.data:
                    ERR[key] = f"http {r.status} at {pos}"
                    break
                self.wfile.write(r.data)
                pos += len(r.data)
                step = min(step * 2, 8 << 20)
        except (BrokenPipeError, ConnectionResetError):
            pass                                       # ffmpeg has what it needs
        except Exception as e:
            ERR[key] = repr(e)[:120]
        self.close_connection = True


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
srv.daemon_threads = True
PORT = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()


def place(vid, dur, k):
    """k non-overlapping 30 s segments spread over the video, away from its first and last seconds."""
    L = min(30.0, dur - 12)
    if L < 12:
        return []
    lo, hi = dur * 0.04 + 2, dur * (0.90 if dur > 600 else 0.97) - L
    k = max(1, min(k, int((hi - lo + L) // (L + 1))))
    rng = random.Random(int(hashlib.md5(vid.encode()).hexdigest()[:8], 16))
    out = []
    for j in range(k):
        a = lo + (hi - lo + L) * j / k
        b = lo + (hi - lo + L) * (j + 1) / k - L
        t0 = round(rng.uniform(a, max(a, b)), 2)
        if out and t0 < out[-1][1] + 0.5:
            t0 = round(out[-1][1] + 0.5, 2)
        out.append([t0, round(t0 + L, 2)])
    return out


def probe(vid):
    """Formats of a video that match the benchmark's ids: {fid: info}, plus the whole info dict (or None and the error)."""
    r = None
    for _ in range(2):
        r = subprocess.run([YT, "-J", "--no-warnings", "--js-runtimes", "node", f"https://www.youtube.com/watch?v={vid}"], capture_output=True, text=True, timeout=120)
        try:
            j = json.loads(r.stdout)
            break
        except ValueError:
            time.sleep(2)
    else:
        return None, None, r.stderr[-120:].replace("\n", " ")
    fm = {}
    for f in j.get("formats", []):
        vc = (f.get("vcodec") or "none")[:4]
        if vc not in ("avc1", "vp09", "vp9", "av01") or f.get("acodec") not in (None, "none") or not (f.get("protocol") or "").startswith("http"):
            continue
        w, h = f.get("width") or 0, f.get("height") or 0
        if (f.get("fps") or 0) > 30 or f.get("dynamic_range") not in (None, "SDR") or w < h:
            continue
        if f["format_id"] in ("134", "135", "136", "137", "243", "244", "247", "248", "396", "397", "398", "399") and h <= args.max_h:
            fm[f["format_id"]] = f
    return j, fm, ""


ROUNDS = 4


def one(p):
    vid = p["id"]
    seg = ROOT / "seg" / vid
    old = json.load(open(seg / "meta.json")) if (seg / "meta.json").exists() else None
    if old and not old["missing"]:
        return vid, "skip"
    segs, first, bad, info = (old or p).get("segments"), None, [], None
    for rnd in range(ROUNDS):                          # a host may start to refuse a set of URLs halfway: probe again and fetch what is missing
        j, fm, err = probe(vid)
        if j is None:
            if rnd == 0:
                return vid, "FAIL probe " + err
            continue
        big = [f for f in fm.values() if f["height"] >= 720]
        fps = {round(f.get("fps") or 0) for f in big}
        if first is None:
            if len(big) < 4 or len(fps) != 1 or not fps <= {24, 25, 30}:
                return vid, f"skip formats: {len(big)} of >=720 lines, fps {sorted(fps)}"
            segs = segs or place(vid, j["duration"], p["k"])
            if not segs:
                return vid, "skip short"
            first, info = sorted(fm), dict(fps=fps.pop(), dur=j["duration"], title=j.get("title"))
        for fid, f in fm.items():
            size = f.get("filesize")
            if not size:
                h = HTTP.request("GET", f["url"], headers={**f["http_headers"], "Range": "bytes=0-1"}, timeout=20)
                size = int((h.headers.get("Content-Range") or "/0").rsplit("/", 1)[1])
            TABLE[f"{vid}.{fid}"] = (f["url"], f["http_headers"], size)
        bad = []

        def cut(k, t0, t1, fid):
            d = seg / f"s{k}"
            d.mkdir(parents=True, exist_ok=True)
            out = d / f"{fid}.mkv"
            key = f"{vid}.{fid}"
            if out.exists():
                return
            if key not in TABLE or key in dead:
                bad.append(f"s{k}/{fid}: {ERR.get(key, 'no url')}")
                return
            tmp = d / f"{fid}.part.mkv"
            ERR.pop(key, None)
            r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", f"{max(t0 - 0.5, 0):.3f}", "-i", f"http://127.0.0.1:{PORT}/{key}", "-to", f"{t1 + 1.0:.3f}",
                                "-c", "copy", "-copyts", "-an", str(tmp)], capture_output=True, text=True)
            if r.returncode == 0 and not r.stderr.strip() and key not in ERR and tmp.exists() and tmp.stat().st_size > 20000:
                tmp.rename(out)
                return
            tmp.unlink(missing_ok=True)
            if "403" in ERR.get(key, ""):
                dead.add(key)
            bad.append(f"s{k}/{fid}: {ERR.get(key, '')} {' '.join(r.stderr.split())[-80:]}")

        dead = set()
        with cf.ThreadPoolExecutor(6 if rnd == 0 else 3) as ex:
            list(ex.map(lambda a: cut(*a), [(k, t0, t1, fid) for fid in first for k, (t0, t1) in enumerate(segs)]))
        if not bad:
            break
        time.sleep(1 + 2 * rnd)
    for fid in first or []:
        TABLE.pop(f"{vid}.{fid}", None)
    json.dump(dict(id=vid, formats=first, segments=segs, missing=sorted(bad), **(info or {})), open(seg / "meta.json", "w"))
    return vid, f"ok {len(segs)} segments, {len(first)} encodes, {rnd + 1} rounds" + (f", missing {len(bad)}: {bad[0]}" if bad else "")


todo = [json.loads(l) for l in open(args.plan) if l.strip()]
t0 = time.time()
with cf.ThreadPoolExecutor(args.workers) as ex:
    futs = {ex.submit(one, p): p["id"] for p in todo}
    for n, f in enumerate(cf.as_completed(futs), 1):
        try:
            vid, msg = f.result()
        except Exception as e:
            vid, msg = futs[f], "FAIL " + repr(e)[:160]
        print(f"{n}/{len(todo)} {time.time() - t0:.0f}s {vid} {msg}", flush=True)
