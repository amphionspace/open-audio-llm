"""Aggregate followwrong_score.py (tasks/32 AF-435 item 1 white-box, 12-07). Per model and per enrollment-similarity bin:
- margin m(E): mean-token log p(target words) - mean-token log p(dominant other's words), true enrollment;
  share of windows with m(E) < 0 (the model believes the other's words more);
- reliance: m(E) - m(E'), how much the true enrollment moves the preference toward the target (E' = swapped);
- log p(target) per token under E and E' separately (is a drop in the target or a rise of the other behind it);
- encoder selectivity (1 - cos true vs swapped enrollment) at the last audio-tower layer on target-only / other-only
  mixture tokens;
- the model's served wrong-speaker rate on the same windows (follow_wrong.py flags), for orientation.
Differences to 11.17 are paired over windows, 95% bootstrap intervals.
usage: followwrong_report.py DIR   (DIR/<model>/shard-*.jsonl; writes DIR/report.md)"""
import glob
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
B = "/workspace/data/ae-runs/"
BASE = "whitebox-merge-v18a-es116inc"
MODELS = [("11.17", BASE), ("t29-1万步", "ts-overlap-t29simnegasr-s10000"), ("encreplay-3万步", "ts-overlap-encreplay001-s30000"),
          ("t31-3万步(阶段1终)", "ts-overlap-t31-dialog-s30000"), ("12.05", "ts-overlap-t32-noctxr7-s19332"),
          ("t38-3万步(成对)", "ts-overlap-t38-pair-s30000")]  # tasks/38; absent dirs are skipped
BINS = [("全部", lambda l: True), ("目标相似度<0.4", lambda l: l["target_sim"] < 0.4),
        ("0.4–0.6", lambda l: 0.4 <= l["target_sim"] < 0.6), ("≥0.6", lambda l: l["target_sim"] >= 0.6),
        ("差<0.1", lambda l: l["sim_margin"] < 0.1), ("差≥0.3", lambda l: l["sim_margin"] >= 0.3)]
spec = importlib.util.spec_from_file_location(
    "fw", "/workspace/workspace/mingdong/repo/oal-think-exp/runs/zh-spelling-think-grpo-20261115/scripts/follow_wrong.py")
fw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fw)


def load(cache):
    rows = {}
    for f in glob.glob(str(D / cache / "shard-*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            rows[r["id"]] = r
    return rows


def own_run(cache):
    runs = [r for r in sorted(glob.glob(f"{B}{cache}/runs/run-*")) if "ts-asr-first-other@v3-20261105" in open(r + "/run.json").read()
            and Path(r + "/predictions.jsonl").exists()]
    return runs[-1] if runs else None


def per(r, key):
    s = r["scores"][key]
    return s["logp"] / max(s["n"], 1)


def metrics(r):
    mE, mX = per(r, "TE") - per(r, "DE"), per(r, "TX") - per(r, "DX")
    sel = r.get("selectivity") or {}
    return {"m": mE, "neg": float(mE < 0), "rel": mE - mX, "tE": per(r, "TE"), "tX": per(r, "TX"), "dE": per(r, "DE"),
            "dX": per(r, "DX"), "none": r["scores"]["TE"]["none"],
            "selT": sel.get("target_only", {}).get("layers", [np.nan])[-1],
            "selO": sel.get("other_only", {}).get("layers", [np.nan])[-1]}


def boot(d, n=2000, seed=0):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return "-"
    rng = np.random.default_rng(seed)
    bs = rng.choice(d, (n, len(d))).mean(1)
    return f"{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


def main():
    data = {name: load(cache) for name, cache in MODELS}
    ids = sorted(set.intersection(*(set(v) for v in data.values() if v)))
    present = [n for n, _ in MODELS if data[n]]
    flags = {}
    for name, cache in MODELS:
        run = own_run(cache)
        flags[name] = fw.flags(run) if run else {}
    lines = [f"# first-other 跟错人白盒（12-07）\n\n窗口 {len(ids)} 个（11.17 first-other 在场、非 control）；模型 {', '.join(present)}。\n"]
    agree = {n: [sum(r["own_agree"][i] for r in data[n].values() if "own_agree" in r) for i in (0, 1)] for n in present}
    lines.append("HF 与线上输出逐 token 一致率：" + "；".join(f"{n} {a / max(b, 1):.4f}（{b} token）" for n, (a, b) in agree.items()) + "\n")
    M = {n: {i: metrics(data[n][i]) for i in ids} for n in present}
    lab = {i: data[present[0]][i]["labels"] for i in ids}
    cols = [("m", "偏好差 m(E)"), ("neg", "偏向别人的比例"), ("rel", "注册依赖 m(E)−m(E')"), ("tE", "目标词 logp/E"),
            ("tX", "目标词 logp/E'"), ("dE", "别人词 logp/E"), ("selT", "选择性·目标段"), ("selO", "选择性·别人段")]
    for bname, pred in BINS:
        sel_ids = [i for i in ids if bname == "全部" or (lab[i].get("target_sim") is not None
                                                         and lab[i].get("sim_margin") is not None and pred(lab[i]))]
        lines.append(f"\n## {bname}（n={len(sel_ids)}）\n")
        head = "| 模型 | 跟错人(线上) | " + " | ".join(c for _, c in cols) + " |"
        lines += [head, "|" + "---|" * (len(cols) + 2)]
        for n in present:
            fl = flags[n]
            wr = [fl[i][1] for i in sel_ids if i in fl]
            vals = [np.nanmean([M[n][i][k] for i in sel_ids]) for k, _ in cols]
            lines.append(f"| {n} | {100 * np.mean(wr):.1f}% | " + " | ".join(f"{v:.3f}" for v in vals) + " |" if wr else
                         f"| {n} | - | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
        lines.append("\n对 11.17 的配对差（95% bootstrap）：\n")
        lines += ["| 模型 | " + " | ".join(c for _, c in cols) + " |", "|" + "---|" * (len(cols) + 1)]
        for n in present[1:]:
            lines.append(f"| {n} | " + " | ".join(boot([M[n][i][k] - M["11.17"][i][k] for i in sel_ids]) for k, _ in cols) + " |")
    # where do the new wrong-speaker windows sit: margin change on windows that turned wrong vs stayed right
    lines.append("\n## 新增跟错人窗口（线上 11.17 对、该模型错）的偏好差变化\n")
    for n in present[1:]:
        f0, f1 = flags["11.17"], flags[n]
        new = [i for i in ids if i in f0 and i in f1 and f1[i][1] and not f0[i][1]]
        stay = [i for i in ids if i in f0 and i in f1 and not f1[i][1] and not f0[i][1]]
        lines.append(f"- {n}：新增 {len(new)} 个，m 变化 {boot([M[n][i]['m'] - M['11.17'][i]['m'] for i in new])}，"
                     f"注册依赖变化 {boot([M[n][i]['rel'] - M['11.17'][i]['rel'] for i in new])}；"
                     f"两者都对的 {len(stay)} 个：m 变化 {boot([M[n][i]['m'] - M['11.17'][i]['m'] for i in stay])}，"
                     f"注册依赖变化 {boot([M[n][i]['rel'] - M['11.17'][i]['rel'] for i in stay])}")
    (D / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
