"""Fetch plan and split of the v3 additions: curated candidates -> data/v3/meta/{plan,videos}.json(l).

Shows of the v2 test and validation splits never enter training. Whole new shows are set aside for an extra
validation set (val2) and an extra, never-tuned-on test set (test2); everything else is training data.
"""
import collections, hashlib, json, re, sys
from pathlib import Path
M = Path("data/v3/meta")
L = json.load(open(M / "pool.json")); R = json.load(open(sys.argv[1])); R = R.get("result", R)
V = json.load(open("data/meta/videos.json"))
split = {v["show"]: v["split"] for v in V}
to = {m["from"]: m["to"] for m in R["merged"]["merge"]}
def canon(s):
    for _ in range(5):
        if s not in to or to[s] == s: break
        s = to[s]
    return s
leak = {x["n"]: x["to"] for x in R["merged"]["leaks"]}
# second, mechanical leak check on the titles: any name of a held-out show puts the video in that show
HELD = {
 "arknights": r"arknights|アークナイツ|明日方舟", "classroom_of_the_elite": r"classroom of the elite|実力至上主義", "devils_crest": r"devils.? crest|デモンズ.?クレスト", "exiled_heavy_knight": r"exiled heavy knight|重騎士",
 "hunter_x_hunter": r"hunter ?[x×] ?hunter", "keroro": r"keroro|ケロロ|sgt\.? frog", "laid_off_cheat_mage": r"laid-?off cheat|解雇された|解雇?付与|チート付与|chi-?fuyo|チー付与", "osomatsu_san": r"osomatsu|おそ松", "patlabor": r"patlabor|パトレイバー",
 "perrine_monogatari": r"perrine|ペリーヌ", "pokemon": r"pok[eé]|ポケモン|ポケット ?モンスター|ポケトゥーン|pikachu|ピカチュウ|gotcha!", "red_river": r"red river|天は赤い河", "takopi": r"takopi|タコピー", "the_fable": r"the fable|ザ.?ファブル",
 "tougen_anki": r"tougen anki|桃源暗鬼", "vermilion_mask": r"vermilion mask|朱の|朱き|朱色の仮面|shuiro no kamen", "virgin_punk": r"virgin punk|ヴァージン", "wind_breaker": r"wind breaker|ウィンドブレ", "world_trigger": r"world trigger|ワールドトリガー",
 "alya_russian": r"alya|アーリャ|ロシア語でデレる", "akuyaku_ojisan": r"悪役令嬢転生おじさん|bureaucrat to villainess", "advanced_medicine_magic": r"高度に発達した医学|advanced medicine", "arcanadea": r"arcanadea|アルカナディア", "now_that_we_draw": r"now that we draw", 
 "kekkaishi_ichirinka": r"結界師の一輪|kekkaishi no ichirin|barrier master", "paris_ni_saku_etoile": r"パリに咲く|etoile", "shinigami_yasashii_uso": r"死神の優しい嘘",
 "fate": r"\bfate\b|fgo|フェイト|grand order", "firefly_wedding": r"firefly wedding|ホタルの嫁入り|hotaru no yomeiri", "frieren": r"frieren|フリーレン", "girls_und_panzer": r"girls (und|&|＆) ?panzer|ガールズ ?[&＆] ?パンツァー|ガルパン", "guilty_crown": r"guilty crown|ギルティ ?クラウン|egoist",
 "honzuki_no_gekokujou": r"本好きの下剋上|ascendance of a bookworm", "loser_ranger": r"loser ranger|戦隊大失格|go! go! loser", "mashle": r"mashle|マッシュル", "puparia": r"puparia", "reborn_space_mercenary": r"space mercenary|宇宙船で傭兵|最強装備と宇宙船", "tezuka_girl_warrior": r"プライム.?ローズ|おさむーびー",
 "toushin_tenseiki": r"闘神転生記", "worlds_strongest_witch": r"strongest witch|最強の魔女"}
drop = collections.Counter(); out = []; seen = set()
for it in R["items"]:
    n = it["n"]
    if n >= len(L) or n in seen: continue
    seen.add(n); c = L[n]; title = f"{c['title']}"; show = canon(it["show"])
    if n in leak: show = leak[n]
    for s, rx in HELD.items():
        if re.search(rx, title, re.I) or (s == "pokemon" and re.search("pok[eé]mon|ポケモン", c["ch"] or "", re.I)): show = s
    sp = split.get(show, "new")
    if sp in ("test", "val"): drop["show of the v2 " + sp + " split"] += 1; continue
    if it["conf"] < 2: drop["not sure it is 2D animation"] += 1; continue
    if it["era"] == "pre2000": drop["film era"] += 1; continue
    if re.search(r"60 ?fps|upscale|remaster(ed)? by|AI ?(anime|アニメ)", title, re.I): drop["interpolated / upscaled"] += 1; continue
    out.append(dict(id=c["id"], show=show, kind=it["kind"], era=it["era"], conf=it["conf"], dur=c["dur"], title=c["title"], known=sp == "train"))
new = sorted({v["show"] for v in out if not v["known"]}); h = lambda s: int(hashlib.md5(("v3" + s).encode()).hexdigest()[:8], 16) / 2 ** 32
sp2 = {s: "test2" if h(s) < 0.05 else "val2" if h(s) < 0.10 else "train" for s in new}
for v in out: v["split"] = sp2.get(v["show"], "train")
def k(v):
    d = v["dur"]; return 1 if d < 75 else 2 if d < 150 else 3 if d < 420 else 5 if d < 1000 else 7
out.sort(key=lambda v: (v["split"] == "train", hashlib.md5(v["id"].encode()).hexdigest()))       # held-out shows first, then a random order
EX = set(json.load(open(M / "exclude.json"))["train"]) if (M / "exclude.json").exists() else set()
for v in V + out:                                                                              # a held-out show under another title, also in the older training split
    for s, rx in HELD.items():
        if v["split"] == "train" and v["id"] not in EX and re.search(rx, v.get("title") or "", re.I): print(f"WARNING: training video {v['id']} looks like the held-out show {s}: {v['title']}")
json.dump(out, open(M / "videos.json", "w"), ensure_ascii=False, indent=0)
open(M / "plan.jsonl", "w").write("\n".join(json.dumps(dict(id=v["id"], k=k(v))) for v in out) + "\n")
print("dropped:", dict(drop))
for s in ("train", "val2", "test2"):
    w = [v for v in out if v["split"] == s]; print(s, len(w), "videos", len({v["show"] for v in w}), "shows", sum(k(v) for v in w), "segments planned", collections.Counter(v["kind"] for v in w))
