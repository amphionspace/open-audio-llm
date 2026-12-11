"""Delivery-v3 TS gate items from summary.json, counted as summary_compare.py does (error rate = errors / reference units;
false alarms and misses as counts = rate x utterances):
- zh v20 without the first-other splits (dataset versions containing "firstother"; first-other and first-other-pair
  are judged on their own suites; user 12-11), the v12 rows' successor: CER / FA / miss;
- en v4, es v4: CER / FA / miss; customer TS: errors / FA / miss;
- tdtech badcase v4 (hotword_bench metrics): every metric of its summary rows, for the owner-mode and number checks.
usage: v3_ts_items.py NAME=RUNMAP ...   (RUNMAP = v3_runs.py output)"""
import collections, json, sys
from pathlib import Path


def runs(path):
    return dict(l.split() for l in open(path) if l.strip())


def metrics(run):
    return json.loads((Path(run) / "summary.json").read_text())


def ts(run, lang, exclude=None):
    t = collections.Counter()
    for key, m in metrics(run)["metrics"].items():
        src, task, language = key.split("/")
        if task != "ts_asr" or language != lang or (exclude and exclude in src):
            continue
        neg = m.get("negative_utterances") or 0
        t["err"] += m.get("errors") or 0; t["ref"] += m.get("reference_units") or 0
        t["fa"] += round(neg * (m.get("false_alarm_rate") or 0)); t["miss"] += round((m["utterances"] - neg) * (m.get("miss_rate") or 0))
    return t


ITEMS = [("zh v20 w/o first-other", "d27/zh", "zh", "firstother"), ("en v4", "d27/en", "en", None),
         ("es v4", "d27/es", "es", None), ("customer TS", "d27/customer-ts", "zh", None)]
models = [(a.split("=", 1)[0], runs(a.split("=", 1)[1])) for a in sys.argv[1:]]
print(f"{'item':24s} " + " ".join(f"{n:>24s}" for n, _ in models) + "   (CER% / FA / miss)")
for label, suite, lang, excl in ITEMS:
    cells = []
    for _, r in models:
        t = ts(r[suite], lang, excl)
        cells.append(f"{100 * t['err'] / t['ref']:7.2f} / {t['fa']:5d} / {t['miss']:5d}")
    print(f"{label:24s} " + " ".join(f"{c:>24s}" for c in cells))
print("\n== tdtech badcase v4 (hotword_bench metrics)")
rows = collections.defaultdict(dict)
for n, r in models:
    for key, m in metrics(r["d27/badcase"])["hotword_bench"]["metrics"].items():
        for k, v in m.items():
            if isinstance(v, (int, float)):
                rows[f"{key}/{k}"][n] = v
for k in sorted(rows):
    print(f"{k:70s} " + " ".join(f"{rows[k].get(n, float('nan')):10.4f}" for n, _ in models))
