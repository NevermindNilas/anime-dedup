"""Build the fetch plan and the show-level split from curated.jsonl + probe.jsonl."""
import json, hashlib, random, collections
cur = {json.loads(l)["id"]: json.loads(l) for l in open("data/meta/curated.jsonl")}
pr = {json.loads(l)["id"]: json.loads(l) for l in open("data/meta/probe.jsonl")}
MERGE = {"pokemon_twilight_wings": "pokemon"}
plan, vids = [], []
for vid, p in pr.items():
    if "formats" not in p or vid not in cur: continue
    fps = round(p.get("fps") or 0)
    if fps not in (24, 25, 30): continue
    fm = [f for f in p["formats"] if f["vc"] in ("avc1", "vp09", "vp9", "av01") and f["h"] in (360, 480, 720, 1080, 1440, 2160) and (f["fps"] or 0) <= 30]
    if sum(1 for f in fm if 720 <= f["h"] <= 1080) < 4: continue
    dur = p["dur"]; rng = random.Random(int(hashlib.md5(vid.encode()).hexdigest()[:8], 16))
    k = 1 if dur < 75 else 2 if dur < 240 else 3 if dur < 720 else 5
    L = min(30.0, dur - 12)
    lo, hi = dur * 0.04 + 2, dur * (0.90 if dur > 600 else 0.97) - L
    segs = []
    for j in range(k):
        a = lo + (hi - lo) * j / k; b = lo + (hi - lo) * (j + 1) / k - (L if k > 1 else 0)
        t0 = round(rng.uniform(a, max(a, b)), 2); segs.append([t0, round(t0 + L, 2)])
    c = cur[vid]; show = MERGE.get(c["show"], c["show"])
    plan.append(dict(id=vid, formats=[f["fid"] for f in fm], segments=segs))
    vids.append(dict(id=vid, show=show, kind=c["kind"], era=c["era"], conf=c["conf"], fps=fps, dur=dur, title=p["title"], nseg=k))
# split by show, stratified by the show's dominant kind; fixed seed
shows = collections.defaultdict(list)
for v in vids: shows[v["show"]].append(v)
rng = random.Random(1234); split = {}
bykind = collections.defaultdict(list)
for s, vs in sorted(shows.items()):
    old = any(v["era"] in ("pre2000", "2000s") for v in vs)
    bykind["old" if old else collections.Counter(v["kind"] for v in vs).most_common(1)[0][0]].append(s)
for kind, ss in sorted(bykind.items()):
    rng.shuffle(ss); nt = max(1, round(len(ss) * 0.16)); nv = max(1, round(len(ss) * 0.08))
    for i, s in enumerate(ss): split[s] = "test" if i < nt else "val" if i < nt + nv else "train"
for v in vids: v["split"] = split[v["show"]]
vids.append(dict(id="fzQ6gRAEoy0", show="shelter", kind="mv", era="2010s", conf=3, fps=24, dur=367, title="Shelter", nseg=2, split="train"))
json.dump(vids, open("data/meta/videos.json", "w"), ensure_ascii=False, indent=0)
open("data/meta/plan.jsonl", "w").write("\n".join(json.dumps(p) for p in plan) + "\n")
c = collections.Counter((v["split"], v["kind"]) for v in vids); print(sorted(c.items()))
print({s: (sum(1 for v in vids if v["split"] == s), sum(v["nseg"] for v in vids if v["split"] == s), len({v["show"] for v in vids if v["split"] == s})) for s in ("train", "val", "test")})
print("test old:", [(v["show"], v["era"]) for v in vids if v["split"] == "test" and v["era"] in ("pre2000", "2000s")])
