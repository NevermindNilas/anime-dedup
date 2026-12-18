"""Probe available formats for curated videos -> data/meta/probe.jsonl"""
import json, subprocess, sys, concurrent.futures as cf
import shutil
YT = shutil.which("yt-dlp") or "yt-dlp"
src, dst = sys.argv[1], sys.argv[2]
done = set()
try: done = {json.loads(l)["id"] for l in open(dst)}
except FileNotFoundError: pass
todo = [json.loads(l) for l in open(src)]
todo = [t for t in todo if t["id"] not in done]
def run(t):
    try:
        p = subprocess.run([YT, "-J", "--no-warnings", "--js-runtimes", "node", f"https://www.youtube.com/watch?v={t['id']}"], capture_output=True, text=True, timeout=120)
        j = json.loads(p.stdout)
    except Exception as e:
        return dict(id=t["id"], error=str(e)[:200] + (p.stderr[-300:] if 'p' in dir() else ""))
    fm = [dict(fid=f["format_id"], vc=(f.get("vcodec") or "")[:4], h=f.get("height"), w=f.get("width"), fps=f.get("fps"), tbr=f.get("tbr"), size=f.get("filesize") or f.get("filesize_approx"))
          for f in j.get("formats", []) if f.get("vcodec") not in (None, "none") and f.get("acodec") in (None, "none") and (f.get("protocol") or "").startswith("http") and f.get("height")]
    return dict(id=t["id"], dur=j.get("duration"), fps=j.get("fps"), upload=j.get("upload_date"), title=j.get("title"), formats=fm)
out = open(dst, "a")
with cf.ThreadPoolExecutor(5) as ex:
    for r in ex.map(run, todo):
        out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
        print(r["id"], r.get("error", "")[:80] or f'{r.get("fps")} {sorted({f["h"] for f in r["formats"]})[-3:]} n={len(r["formats"])}', flush=True)
