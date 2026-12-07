"""Paired TS evaluation report (tasks/38, 12-07): ts-asr-first-other-pair (ts_asr_nearfar@firstother-pair-v1-20261207),
the same meeting window sent with each present talker's enrollment. Does the output switch with the enrollment?

Per present sample: CER against the enrolled person's reference; "followed" = non-empty output whose normalized edit
distance to that person's words is smaller than to every other talker's words in the window (window_utts); "wrong" =
closer to some other talker; "empty". Per window (pair_window): all targets followed. Per pair of targets of one window:
"collapsed" = both outputs non-empty and >= 0.8 similar to each other (the model gave the same answer to two different
enrollments). Breakdowns by stratum (crowded / control) and target_sim bin; paired differences to the first model with
95% bootstrap intervals over windows.
usage: pair_report.py NAME=RUN_DIR [NAME=RUN_DIR ...]   (amphion-eval venv python; the first NAME is the reference)"""
import collections
import itertools
import json
import re
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein

PUNCT = re.compile(r"[\s\W_]+", re.UNICODE)


def norm(t):
    return PUNCT.sub("", (t or "").lower())


def nd(a, b):
    return Levenshtein.normalized_distance(a, b) if (a or b) else 0.0


def load(run):
    samples = {json.loads(line)["id"]: json.loads(line) for line in open(f"{run}/samples.jsonl")}
    preds = {p["id"]: p for p in map(json.loads, open(f"{run}/predictions.jsonl"))}
    rows = {}
    for i, s in samples.items():
        lab = s["record"].get("labels") or {}
        if lab.get("kind") != "pos" or i not in preds:
            continue
        meta = s["record"].get("metadata") or {}
        tgt = meta.get("target_speaker")
        others = collections.defaultdict(str)
        for u in meta.get("window_utts") or []:
            if u["speaker"] != tgt:
                others[u["speaker"]] += u.get("text", "")
        out, ref = norm(preds[i].get("prediction")), norm(s["reference"])
        d_own = nd(out, ref)
        d_oth = min([nd(out, norm(t)) for t in others.values() if norm(t)] or [1.0])
        state = "empty" if not out else "followed" if d_own < d_oth else "wrong"
        # a window = (scenario, pair_window): AliMeeting's ef / en / ed enrollments share pair_window
        rows[i] = {"window": (lab.get("scenario"), lab.get("pair_window")), "stratum": lab.get("stratum"), "sim": lab.get("target_sim"),
                   "out": out, "state": state, "err": Levenshtein.distance(out, ref), "n": len(ref)}
    return rows


def window_stats(rows):
    by = collections.defaultdict(list)
    for r in rows.values():
        by[r["window"]].append(r)
    full, coll = {}, {}
    for w, rs in by.items():
        if len(rs) < 2:
            continue
        full[w] = float(all(r["state"] == "followed" for r in rs))
        pairs = list(itertools.combinations(rs, 2))
        coll[w] = np.mean([float(bool(a["out"] and b["out"]) and 1 - nd(a["out"], b["out"]) >= 0.8) for a, b in pairs])
    return full, coll


def boot(diffs, n=2000):
    d = np.asarray(diffs, float)
    if not len(d):
        return "-"
    bs = np.random.default_rng(0).choice(d, (n, len(d))).mean(1)
    return f"{100 * d.mean():+.2f} [{100 * np.percentile(bs, 2.5):+.2f}, {100 * np.percentile(bs, 97.5):+.2f}]"


def main():
    runs = [a.split("=", 1) for a in sys.argv[1:]]
    data = {n: load(r) for n, r in runs}
    names = [n for n, _ in runs]
    ids = sorted(set.intersection(*(set(v) for v in data.values())))
    print(f"# 成对评测（ts-asr-first-other-pair）\n\n在场样本 {len(ids)} 条，窗口 {len({data[names[0]][i]['window'] for i in ids})} 个\n")
    cuts = [("全部", lambda r: True), ("拥挤", lambda r: r["stratum"] == "crowded"), ("清晰对照", lambda r: r["stratum"] == "control"),
            ("目标相似度<0.4", lambda r: r["sim"] is not None and r["sim"] < 0.4),
            ("0.4–0.6", lambda r: r["sim"] is not None and 0.4 <= r["sim"] < 0.6), ("≥0.6", lambda r: r["sim"] is not None and r["sim"] >= 0.6)]
    print("| 分档 | 模型 | n | 跟对人 | 跟错人 | 不出字 | 字错率 |\n|---|---|---:|---:|---:|---:|---:|")
    for cname, f in cuts:
        for n in names:
            sel = [data[n][i] for i in ids if f(data[names[0]][i])]
            c = collections.Counter(r["state"] for r in sel)
            cer = 100 * sum(r["err"] for r in sel) / max(sum(r["n"] for r in sel), 1)
            print(f"| {cname} | {n} | {len(sel)} | {100 * c['followed'] / len(sel):.2f}% | {100 * c['wrong'] / len(sel):.2f}% | "
                  f"{100 * c['empty'] / len(sel):.2f}% | {cer:.2f} |")
    print("\n| 模型 | 整窗全对 | 输出塌缩（同窗两人输出 ≥0.8 相同） |\n|---|---:|---:|")
    ws = {n: window_stats({i: data[n][i] for i in ids}) for n in names}
    for n in names:
        full, coll = ws[n]
        print(f"| {n} | {100 * np.mean(list(full.values())):.2f}% | {100 * np.mean(list(coll.values())):.2f}% |")
    base = names[0]
    print(f"\n对 {base} 的配对差（百分点，95% bootstrap）：\n\n| 模型 | 跟错人（按条） | 整窗全对（按窗） | 输出塌缩（按窗） |\n|---|---|---|---|")
    for n in names[1:]:
        wrong = [float(data[n][i]["state"] == "wrong") - float(data[base][i]["state"] == "wrong") for i in ids]
        wins = sorted(set(ws[n][0]) & set(ws[base][0]))
        print(f"| {n} | {boot(wrong)} | {boot([ws[n][0][w] - ws[base][0][w] for w in wins])} | "
              f"{boot([ws[n][1][w] - ws[base][1][w] for w in wins])} |")


if __name__ == "__main__":
    main()
