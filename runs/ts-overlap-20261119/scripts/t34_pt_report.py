"""tasks/34 Portuguese part of the final report (README "完成条件", rows 葡语普通识别 and 葡语热词、TS): one candidate's
pt-pt lane runs (launch_t32_gate.sh part pt) against 11.17's runs on the same six suites (scoring v6, 12-03).
- pt-asr-test: WER per suite and pooled, and the share tagged Portuguese (gate >= 93%).
- TS v2, cross-lingual enrollment, babble: error rate / false alarms / misses as summary_compare.py counts them.
- hotword-bench-pt and ts-asr-hotwords-pt (summary.json has hotword_bench.metrics instead of metrics): error rate and
  hotword recall per subset / prompt mode.
Gate: TS v2, cross-lingual, hotword-bench-pt and TS hotwords error rates all below 11.17 (pooled for TS v2 and
cross-lingual, per subset / mode for the hotword suites).
usage: t34_pt_report.py NAME TAG   (amphion-eval python -I; e.g. ts-overlap-t34-pt-ck4848 pt-ck4848)
"""
import collections
import glob
import json
import sys

NAME, TAG = sys.argv[1:3]
R1117 = "/workspace/data/ae-runs/whitebox-merge-v18a-es116inc/runs/"
BASE = {"asr/pt-asr-test@": "run-20261203T083748Z-4755bb5b", "asr/asr-babble-bench-pt@": "run-20261203T084018Z-ace828a1",
        "asr/hotword-bench-pt@": "run-20261203T083818Z-831822b4",
        "asr/ts-asr-crosslingual-pt@": "run-20261203T084137Z-4cafb21b",
        "asr/ts-asr-benchmark-pt@v2": "run-20261203T083918Z-e3219da6",
        "asr/ts-asr-hotwords-pt@": "run-20261203T084216Z-9b1d4a98"}

runs = {}
for path in sorted(glob.glob(f"/workspace/data/ae-runs/{NAME}/runs/*/run.json")):
    config = json.load(open(path))["config"]
    served = config.get("served_model") or config.get("tsasr_served_model") or ""
    if served.rsplit("-", 2)[0] != f"{TAG}-pt-pt":
        continue
    for needle in BASE:
        if needle in (config.get("eval_set") or ""):
            runs[needle] = path.rsplit("/", 1)[0]  # last one wins (runs are sorted oldest first)


def summary(run):
    return json.load(open(run + "/summary.json"))


def aggregate(metrics):
    t = collections.Counter()
    for m in metrics.values():
        negative = m.get("negative_utterances") or 0
        t["err"] += m.get("errors") or 0
        t["ref"] += m.get("reference_units") or 0
        t["fa"] += round(negative * (m.get("false_alarm_rate") or 0))
        t["neg"] += negative
        t["miss"] += round((m["utterances"] - negative) * (m.get("miss_rate") or 0))
    return t


def pooled(t):
    return f"{100 * t['err'] / max(t['ref'], 1):6.2f} FA {t['fa']}/{t['neg']} miss {t['miss']}"


verdicts = []
missing = [n for n in BASE if n not in runs]
for needle, base_id in BASE.items():
    if needle not in runs:
        continue
    base, cand = summary(R1117 + base_id), summary(runs[needle])
    print(f"== {needle.split('/')[1].rstrip('@')}   11.17 {base_id}   {TAG} {runs[needle].rsplit('/', 1)[1]}")
    if "hotword_bench" in cand:
        bm, cm = base["hotword_bench"]["metrics"], cand["hotword_bench"]["metrics"]
        print(f"  {'subset/mode':32s} {'11.17 err':>9s} {'cand err':>9s} {'11.17 rec':>9s} {'cand rec':>9s}")
        for key, m in cm.items():
            b = bm.get(key, {})
            be, ce = 100 * (b.get("error_rate") or 0), 100 * (m.get("error_rate") or 0)
            print(f"  {key:32s} {be:9.2f} {ce:9.2f} {100 * (b.get('recall') or 0):9.2f} {100 * (m.get('recall') or 0):9.2f}"
                  f"  {'lower' if ce < be else 'NOT lower'}")
            verdicts.append((f"{needle} {key}", ce < be))
        continue
    bt, ct = aggregate(base["metrics"]), aggregate(cand["metrics"])
    print(f"  pooled   11.17 {pooled(bt)}   {TAG} {pooled(ct)}")
    for key, m in cand["metrics"].items():
        b = base["metrics"].get(key, {})
        print(f"    {key:62s} {100 * (b.get('error_rate') or 0):7.2f} {100 * (m.get('error_rate') or 0):7.2f}")
    if needle in ("asr/ts-asr-benchmark-pt@v2", "asr/ts-asr-crosslingual-pt@"):
        lower = ct["err"] / max(ct["ref"], 1) < bt["err"] / max(bt["ref"], 1)
        verdicts.append((needle, lower))
    if needle == "asr/pt-asr-test@":
        counts = collections.Counter()
        for line in open(runs[needle] + "/predictions.jsonl", encoding="utf-8"):
            p = json.loads(line)
            if p.get("status") == "success" and p.get("task") == "asr":
                counts[p.get("predicted_language")] += 1
        n = sum(counts.values())
        share = 100 * counts["Portuguese"] / max(n, 1)
        print(f"  tagged Portuguese {counts['Portuguese']}/{n} = {share:.2f}%  (gate >= 93%); other: "
              + ", ".join(f"{k} {v}" for k, v in counts.most_common(4) if k != "Portuguese"))
        verdicts.append(("pt tag >= 93%", share >= 93))
print("== verdict")
for name, ok in verdicts:
    print(f"  {'pass' if ok else 'FAIL'}  {name}")
print(f"  missing runs: {', '.join(missing)}" if missing else "  all six suites present")
