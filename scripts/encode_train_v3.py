"""One random low-priority re-encode per fetched v3 training segment (needs no labels). Stops when data/v3/meta/encode.stop exists."""
import hashlib, json, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.argv = [sys.argv[0], "none"] + sys.argv[1:]                      # encode_tiers runs its own loop over a split: give it an empty one
sys.path.insert(0, str(Path(__file__).resolve().parent))
import encode_tiers as T
R = Path(__file__).resolve().parents[1] / "data/v3"; STOP = R / "meta/encode.stop"
split = {v["id"]: v["split"] for v in json.load(open(R / "meta/videos.json"))}
def job(seg):
    if STOP.exists(): return None
    rng = random.Random(int(hashlib.md5((seg.parent.name + seg.name).encode()).hexdigest()[:8], 16)); n, (h, a), info = T.random_recipe(rng)
    a = [x if x not in ("slow", "medium") else "fast" for x in a]
    if T.best_source(seg) is None: return None
    try: r = T.encode(seg, n, h, a, info["scale"])
    except Exception as e: r = "ERROR " + repr(e)[:120]
    if r.startswith("ERROR"): return f"{seg.parent.name}/{seg.name} {r}"
    (seg / "re.json").write_text(json.dumps({n: info}) if r.startswith("ok") else "{}"); return f"{seg.parent.name}/{seg.name} {n} {r}"
done = set(); W = int(sys.argv[2]) if len(sys.argv) > 2 else 5
with ThreadPoolExecutor(W) as ex:
    while not STOP.exists():
        todo = [s for m in R.glob("seg/*/meta.json") if split.get(m.parent.name) == "train" for s in sorted(m.parent.glob("s*")) if s not in done and not (s / "re.json").exists()]
        done.update(todo)
        for r in ex.map(job, todo):
            if r: print(time.strftime("%H:%M:%S"), r, flush=True)
        time.sleep(5)
