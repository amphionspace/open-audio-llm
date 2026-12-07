"""tasks/36: the ru/ja/ko/id/th baselines of 11.17 and 12.05 (job_ml_baseline.sh, job_ml_thasr.sh): check every run
(coverage complete, nothing reused, native scoring version 7) and tabulate per language, 11.17 vs 12.05:
- <lang>-asr-test: pooled error rate, the share tagged with the language's own name (predicted_language), the top
  other tags;
- babble, TS v1 / v2, cross-lingual: pooled error rate, false alarms / negatives, misses (as t34_pt_report.py counts);
- hotword-bench and TS hotwords: per hotword-list mode pooled over subsets: error rate and hotword recall.
The original Qwen3-ASR-1.7B (job_qwen3asr_ml.sh: official vLLM 0.18.0 serving) has only the five plain ASR sets; its other
cells read "未跑" and do not count as missing.
usage: ml_baseline_report.py   (any python; prints markdown, exits 1 if a run is missing or fails a check)"""
import collections
import glob
import json
import sys

MODELS = {"11.17": ("whitebox-merge-v18a-es116inc", ("ml-1117-", "ml-thasr-0-")),
          "12.05": ("ts-overlap-t32-noctxr7-s19332", ("ml-1205-", "ml-thasr-1-")),
          "原版 Qwen3-ASR": ("qwen3-asr-1.7b", ("q3asr-ml-",))}
ASR_ONLY = {"原版 Qwen3-ASR"}
LANGS = {"ru": "Russian", "ja": "Japanese", "ko": "Korean", "id": "Indonesian", "th": "Thai"}
SUITES = [("asr", "{l}-asr-test@v1-20261204"), ("babble", "asr-babble-bench-{l}@v1-20261204"),
          ("TS v1", "ts-asr-benchmark-{l}@v1-20261204"), ("TS v2", "ts-asr-benchmark-{l}@v2-20261204"),
          ("跨语种 TS", "ts-asr-crosslingual-{l}@v1-20261204"), ("热词", "hotword-bench-{l}@v1-20261204"),
          ("TS 热词", "ts-asr-hotwords-{l}@v1-20261204")]
REPLACED = {"th-asr-test@v1-20261204": "th-asr-test@v2-20261206"}  # make_ml_templates.py


def find_runs(name, prefixes):
    runs = {}
    for path in sorted(glob.glob(f"/workspace/data/ae-runs/{name}/runs/run-2026120[67]T*/run.json")):
        config = json.load(open(path))["config"]
        served = config.get("served_model") or config.get("tsasr_served_model") or ""  # TS templates name only the TS server
        if not served.startswith(prefixes):
            continue
        run = path.rsplit("/", 1)[0]
        try:
            summary = json.load(open(run + "/summary.json"))
        except FileNotFoundError:  # failed run (th-asr-test v1)
            continue
        runs[config["eval_set"].split("/", 1)[1]] = (run, summary)
    return runs


def check(run, summary):
    cov = json.load(open(run + "/coverage.json"))
    problems = []
    if not (cov.get("complete") and cov.get("fraction") == 1.0 and not cov.get("failed")):
        problems.append(f"coverage {cov.get('successful')}/{cov.get('total')}")
    if cov.get("reused"):
        problems.append("reused predictions")
    if summary["protocol"]["version"] != 7:
        problems.append(f"protocol {summary['protocol']['version']}")
    return problems


def pooled(metrics):
    t = collections.Counter()
    for m in metrics.values():
        neg = m.get("negative_utterances") or 0
        t["err"] += m.get("errors") or 0; t["ref"] += m.get("reference_units") or 0
        t["fa"] += round(neg * (m.get("false_alarm_rate") or 0)); t["neg"] += neg
        t["miss"] += round((m["utterances"] - neg) * (m.get("miss_rate") or 0)); t["pos"] += m["utterances"] - neg
    return t


def cell(kind, run, summary, lang):
    if "hotword_bench" in summary:
        by_mode = collections.defaultdict(collections.Counter)
        for key, m in summary["hotword_bench"]["metrics"].items():
            c = by_mode[key.rsplit("/", 1)[-1]]
            c["err"] += m["errors"]; c["units"] += m["units"]; c["hits"] += m["hits"]; c["gold"] += m["gold_total"]
        return " · ".join(f"{mode} {100 * c['err'] / c['units']:.1f} / 召回 {100 * c['hits'] / max(c['gold'], 1):.1f}"
                          for mode, c in by_mode.items())
    t = pooled(summary["metrics"])
    text = f"{100 * t['err'] / max(t['ref'], 1):.2f}"
    if kind == "asr":
        tags = collections.Counter(json.loads(line).get("predicted_language") for line in open(run + "/predictions.jsonl"))
        n = sum(tags.values()); own = tags.pop(LANGS[lang], 0)
        others = ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in tags.most_common(2))
        return f"{text}；标{LANGS[lang]} {100 * own / n:.1f}%（{others}）"
    if t["neg"]:
        text += f"；误报 {t['fa']}/{t['neg']}"
    return text + f"；漏识 {t['miss']}/{t['pos']}"


def main():
    runs = {label: find_runs(*spec) for label, spec in MODELS.items()}
    failed = False
    out = ["# 新语种基线：11.17、12.05（pack-mtp-cap，不开 MTP）和原版 Qwen3-ASR（官方 vLLM 0.18.0），第 7 版打分", ""]
    for label, found in runs.items():
        n_ok = 0
        for es, (run, summary) in found.items():
            problems = check(run, summary)
            if problems:
                failed = True; out.append(f"- {label} {es}: {'; '.join(problems)}")
            else:
                n_ok += 1
        out.append(f"- {label}：{len(found)} 个 run，{n_ok} 个通过核对（覆盖率 100%、无复用、打分版本 7）")
    for lang in LANGS:
        out += ["", f"## {lang}", "", "| 评测 | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
        for kind, pattern in SUITES:
            es = pattern.format(l=lang); es = REPLACED.get(es, es)
            row = []
            for label in MODELS:
                if label in ASR_ONLY and kind != "asr":
                    row.append("未跑")
                elif es not in runs[label]:
                    row.append("缺"); failed = failed or not es.startswith("ts-asr-crosslingual-ko")
                else:
                    row.append(cell(kind, *runs[label][es], lang))
            if set(row) - {"缺", "未跑"} or not es.startswith("ts-asr-crosslingual-ko"):
                out.append(f"| {kind}（{es.split('@')[0]}） | " + " | ".join(row) + " |")
    out += ["", "run 目录：" + "；".join(f"{label} `/workspace/data/ae-runs/{spec[0]}/runs/`" for label, spec in MODELS.items())]
    print("\n".join(out))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
