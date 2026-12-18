"""Collect candidate YouTube videos (flat search / channel listings) into data/meta/candidates.jsonl."""
import json, subprocess, sys, concurrent.futures as cf
import shutil
YT = shutil.which("yt-dlp") or "yt-dlp"
Q = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
def run(q):
    url = q if q.startswith("http") else f"ytsearch20:{q}"
    try:
        p = subprocess.run([YT, "--flat-playlist", "--playlist-end", "40", "-J", "--no-warnings", url], capture_output=True, text=True, timeout=150)
        j = json.loads(p.stdout) or {}
    except Exception as e:
        return q, []
    return q, [dict(id=e.get("id"), title=e.get("title"), ch=e.get("channel") or j.get("channel"), dur=e.get("duration"), q=q) for e in (j.get("entries") or []) if e]
seen = set(); out = open(sys.argv[2], "a")
with cf.ThreadPoolExecutor(6) as ex:
    for q, es in ex.map(run, Q):
        n = 0
        for e in es:
            if e["id"] and e["id"] not in seen and e["dur"] and 45 <= e["dur"] <= 1800:
                seen.add(e["id"]); out.write(json.dumps(e, ensure_ascii=False) + "\n"); n += 1
        print(q, len(es), n, flush=True)
