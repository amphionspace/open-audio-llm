"""白盒：first-other 的"跟错人"（复用 oal-think-exp follow_wrong.py 的 flags 定义）按子集/分箱/模型拆解，并估计 pos 字错回退里跟错人的份额。
用法：/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv/bin/python whitebox_ts_followwrong.py
"""
import importlib.util, json, re, collections
from rapidfuzz.distance import Levenshtein
spec = importlib.util.spec_from_file_location("fw", "/workspace/workspace/mingdong/repo/oal-think-exp/runs/zh-spelling-think-grpo-20261115/scripts/follow_wrong.py")
fw = importlib.util.module_from_spec(spec); spec.loader.exec_module(fw)
A = "/workspace/data/ae-runs/"
RUNS = {"11.17": "whitebox-merge-v18a-es116inc/runs/run-20261204T091248Z-9a2df79a", "r1": "ts-overlap-t32-noctx-s10290/runs/run-20261130T041844Z-21fdb8bb",
        "r6": "ts-overlap-t32-noctxr6-s18947/runs/run-20261203T042122Z-4b8dbc4d", "r7": "ts-overlap-t32-noctxr7-s19332/runs/run-20261205T044947Z-41e4ea30"}
fl = {k: fw.flags(A + v) for k, v in RUNS.items()}
lab = {}
for l in open(A + RUNS["11.17"] + "/samples.jsonl"):
    x = json.loads(l); lab[x["id"]] = x["record"]["labels"]
pred = {k: {json.loads(l)["id"]: json.loads(l) for l in open(A + v + "/predictions.jsonl")} for k, v in RUNS.items()}
ref = {i: fw.norm(p["reference"]) for i, p in pred["11.17"].items()}
ids = list(lab)
def strat(i):
    sc = lab[i]["scenario"]; return "crowded-lowsim" if sc.startswith("crowded-lowsim") else sc.split("-")[0]
def t(title, rows, h):
    print(f"\n### {title}\n\n| " + " | ".join(h) + " |\n|" + "---|" * len(h))
    for r in rows: print("| " + " | ".join(map(str, r)) + " |")
P = lambda a, b: f"{100*a/b:.2f}% ({a}/{b})" if b else "-"
rows = []
for s in ["crowded", "crowded-lowsim", "control"]:
    for k in ["pos", "neg"]:
        sel = [i for i in ids if strat(i) == s and lab[i]["kind"] == k]
        if sel: rows.append([s, k, len(sel)] + [P(sum(fl[m][i][1] for i in sel), len(sel)) for m in RUNS])
t("跟错人比例（pos=输出覆盖目标<60% 且>40%非目标；neg=任何输出）", rows, ["子集", "kind", "n"] + list(RUNS))
def bins(key, cuts, kind="pos", mods=("11.17", "r6", "r7")):
    out = collections.OrderedDict()
    for i in ids:
        if lab[i]["kind"] != kind or lab[i].get(key) is None: continue
        v = lab[i][key]; b = next((f"<{c}" for c in cuts if v < c), f">={cuts[-1]}"); out.setdefault(b, []).append(i)
    return [[b, len(ix)] + [P(sum(fl[m][i][1] for i in ix), len(ix)) for m in mods] for b, ix in sorted(out.items(), key=lambda kv: (len(kv[0]), kv[0]))]
for key, cuts in [("target_sim", [0.3, 0.4, 0.5, 0.6]), ("target_overlap_ratio", [0.05, 0.3, 0.5]), ("target_seconds", [5, 10, 20]), ("speakers_in_window", [3, 4, 5]), ("opener_sim", [0.2, 0.3, 0.4]), ("sim_margin", [0.1, 0.2, 0.3, 0.4])]:
    t(f"pos 跟错人按 {key}（全部子集）", bins(key, cuts), ["箱", "n", "11.17", "r6", "r7"])
for fsp in ["other", "target"]:
    sel = [i for i in ids if lab[i]["kind"] == "pos" and lab[i].get("first_speaker") == fsp]
    print(f"\nfirst_speaker={fsp} pos n={len(sel)}：" + "；".join(f"{m} {P(sum(fl[m][i][1] for i in sel), len(sel))}" for m in RUNS))
# 配对
for m in ["r6", "r7"]:
    pos = [i for i in ids if lab[i]["kind"] == "pos"]
    new = [i for i in pos if fl[m][i][1] and not fl["11.17"][i][1]]; fix = [i for i in pos if fl["11.17"][i][1] and not fl[m][i][1]]
    print(f"\n{m} vs 11.17 pos：新增跟错人 {len(new)}，修好 {len(fix)}，净 {len(new)-len(fix)}（pos n={len(pos)}）")
# CER 回退里的份额
pos = [i for i in ids if lab[i]["kind"] == "pos"]
def err(m, i): return Levenshtein.distance(fw.norm(pred[m][i]["prediction"]), ref[i])
for m in ["r1", "r7"]:
    tot = sum(err(m, i) - err("11.17", i) for i in pos); den = sum(len(ref[i]) for i in pos)
    grp = collections.defaultdict(int)
    for i in pos:
        a, b = fl["11.17"][i][1], fl[m][i][1]
        grp["新增跟错人" if b and not a else "已跟错人(两者)" if a and b else "修好" if a and not b else "两者都没跟错人"] += err(m, i) - err("11.17", i)
    print(f"\n{m} pos 总错误增量 {tot}（= +{100*tot/den:.2f} 个点，参考 {den} 字）：" + "；".join(f"{k} {v:+d}（{100*v/den:+.2f} 点）" for k, v in grp.items()))
