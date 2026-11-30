"""tasks/32 G3 (README "完成条件"): the 27 delivery suites (job_t32_d27.sh) of a candidate against a baseline, paired by
utterance, diff = candidate - baseline in points. The rules are the ctx line's gate.py delivery_gate() (zh-ctx-mainline-pair
-20261127, the spec adopted for stage 2):
- ts-asr suites: `ae open-audio-llm compare` of the pinned amphion-eval (ca7d87f), which rescores both runs' frozen
  predictions with scoring v6 and bootstraps every overall rate (2000 resamples);
- hotword suites (not covered by compare): pooled CER and recall resampled by utterance (every condition of one recording
  together), as gate.py does;
- a regression is significantly worse and worse by more than the margin: 0.5 points, 2 points for scene-ts and chime4 (two
  independent trainings already differ by 1.4-1.9 there); a TS false-alarm / miss pair moving in opposite directions with
  the sum not worse by more than the margin is a threshold move, not a regression.
Runs are found under /workspace/data/ae-runs/<NAME>/runs by the suite's eval set (or data config) and, with TAG, by the
served-model names eval_lanes.sh gives that call (<TAG>-asr-<port>), newest complete one.
usage: g3_compare.py BASE_NAME[:TAG] CAND_NAME[:TAG] OUT_DIR   (amphion-eval python)
"""
import importlib.util
import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SRC = Path("/workspace/workspace/mingdong/repo/oal-ctx-grpo/runs/zh-ctx-grpo-20261120/scripts/make_delivery_configs.py")
spec = importlib.util.spec_from_file_location("make_delivery_configs", SRC)
mdc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdc)

RUNS = Path("/workspace/data/ae-runs")
AE = "/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv/bin/ae"
B, SEED = 2000, 20261127  # gate.py's
MARGIN = {"scene-ts": 2.0, "chime4": 2.0}  # others 0.5
HIGHER_BETTER = {"term_hit_rate", "recall", "correction_rate", "keep_rate", "accuracy"}


def bootstrap(an, ad, bn, bd):  # gate.py's: paired bootstrap of a pooled ratio, points
    an, ad, bn, bd = (np.asarray(x, dtype=float) for x in (an, ad, bn, bd))
    rng, diffs = np.random.default_rng(SEED), []
    for _ in range(B // 200):
        idx = rng.integers(0, len(an), (200, len(an)))
        diffs.append(bn[idx].sum(1) / bd[idx].sum(1) - an[idx].sum(1) / ad[idx].sum(1))
    lo, hi = np.percentile(np.concatenate(diffs), [2.5, 97.5])
    a, b = an.sum() / ad.sum(), bn.sum() / bd.sum()
    return 100 * a, 100 * b, 100 * (b - a), (100 * lo, 100 * hi)


def identity(config):
    return config.get("eval_set") or str(config.get("data_config"))


def find(spec_, ident):
    name, _, tag = spec_.partition(":")
    found = []
    for run in sorted((RUNS / name / "runs").glob("run-*")):
        c = json.loads((run / "run.json").read_text())["config"]
        cov = json.loads((run / "coverage.json").read_text()) if (run / "coverage.json").exists() else {}
        served = str(c.get("served_model") or c.get("tsasr_served_model") or "")
        if identity(c) == ident and (not tag or served.startswith(f"{tag}-")) and cov.get("complete") \
                and cov.get("successful") == cov.get("total"):
            found.append(run)
    if not found:
        raise SystemExit(f"no complete run in {spec_} for {ident}")
    return found[-1]


def hotword_rows(run):
    return {(s.get("label"), s["id"], s["condition"]): s for s in map(json.loads, open(run / "hotword-scores.jsonl"))}


def one(item, base, cand, out):
    key, suffix, _ = item
    config = json.loads((mdc.run_dir(suffix) / "run.json").read_text())["config"]
    a, b = find(base, identity(config)), find(cand, identity(config))
    rows = []
    if config.get("evaluator") == "hotwords":
        ra, rb = hotword_rows(a), hotword_rows(b)
        assert ra.keys() == rb.keys(), key
        by_utt = defaultdict(list)
        for k in ra:
            by_utt[(k[0], k[1])].append(k)
        units = list(by_utt.values())

        def total(r, field, listed=False):
            return [sum(r[k][field] for k in ks if not listed or k[2] != "none") for ks in units]
        metrics = [("CER", "error_rate", "errors", "units", False)]
        if sum(total(ra, "gold_total", True)):
            metrics.append(("CER", "recall", "hits", "gold_total", True))
        for group, name, num, den, listed in metrics:
            av, bv, d, ci = bootstrap(total(ra, num, listed), total(ra, den, listed), total(rb, num, listed),
                                      total(rb, den, listed))
            rows.append({"suite": key, "group": group, "metric": name, "base": av, "cand": bv, "diff": d, "ci": ci})
    else:
        path = out / f"cmp-{key}.json"
        with open(path.with_suffix(".log"), "w") as log:
            subprocess.run([AE, "open-audio-llm", "compare", str(a), str(b), "--output", str(path)],
                           stdout=subprocess.DEVNULL, stderr=log, check=True)
        for group, ms in json.loads(path.read_text())["overall"].items():
            for name, x in ms.items():
                if x.get("a") is None:
                    continue
                rows.append({"suite": key, "group": group, "metric": name, "base": 100 * x["a"], "cand": 100 * x["b"],
                             "diff": 100 * x["diff"], "ci": (100 * x["ci"][0], 100 * x["ci"][1])})
    return key, str(a), str(b), rows


def main():
    base, cand, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda it: one(it, base, cand, out), mdc.SUITES))
    rows = [r for _, _, _, rs in results for r in rs]
    for x in rows:
        hb = x["metric"] in HIGHER_BETTER
        x["worse"] = bool(x["ci"][1] < 0 if hb else x["ci"][0] > 0)
        x["better"] = bool(x["ci"][0] > 0 if hb else x["ci"][1] < 0)
        x["margin"] = MARGIN.get(x["suite"], 0.5)
        x["material"] = bool(abs(x["diff"]) > x["margin"])
    regressions, moves = [], []
    for x in rows:
        if not (x["worse"] and x["material"]):
            continue
        if x["metric"] in ("false_alarm_rate", "miss_rate"):
            other = next((y for y in rows if y["suite"] == x["suite"] and y["group"] == x["group"]
                          and y["metric"] == ({"false_alarm_rate", "miss_rate"} - {x["metric"]}).pop()), None)
            if other and other["diff"] < 0 and x["diff"] + other["diff"] <= x["margin"]:
                moves.append((x, other))
                continue
        regressions.append(x)
    lines = [f"# G3：{cand} 对 {base}，交付 27 组，配对 bootstrap 95% CI，差 = 候选 − 基线（百分点）", "",
             f"回退 {len(regressions)} 项，门槛移动 {len(moves)} 对。", "", "| 组 | 分组 | 指标 | 基线 | 候选 | 差 [95% CI] | |",
             "|---|---|---|---:|---:|---|---|"]
    for x in rows:
        flag = "**回退**" if x in regressions else ("门槛移动" if any(x is m[0] or x is m[1] for m in moves)
                                                    else ("更差" if x["worse"] else ("更好" if x["better"] else "")))
        lines.append(f"| {x['suite']} | {x['group']} | {x['metric']} | {x['base']:.2f} | {x['cand']:.2f} | "
                     f"{x['diff']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] | {flag} |")
    lines += ["", "记录："] + [f"- {k}: {a} → {b}" for k, a, b, _ in results]
    (out / "g3.md").write_text("\n".join(lines) + "\n")
    (out / "g3.json").write_text(json.dumps({"base": base, "cand": cand, "rows": rows, "regressions": regressions,
                                             "moves": moves, "runs": {k: [a, b] for k, a, b, _ in results}},
                                            ensure_ascii=False, indent=1))
    print(f"regressions {len(regressions)}, threshold moves {len(moves)}; {out / 'g3.md'}")
    for x in regressions:
        print(f"  {x['suite']} {x['group']} {x['metric']} {x['diff']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]")


if __name__ == "__main__":
    main()
