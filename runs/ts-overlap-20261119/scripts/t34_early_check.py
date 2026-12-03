"""tasks/34 early check (README "中途检查"): the stop lines on one checkpoint's gate runs, which only decide whether
training goes on. Runs are found under /workspace/data/ae-runs/NAME/runs by the served model of launch_t32_gate.sh's
lanes (TAG-t31gates-asrfull, TAG-t31gates-core, TAG-t31gates-es, TAG-ar-ar, TAG-pt-pt) and the eval set.
Counting as summary_compare.py (false alarms = negatives x rate, per (task, language)) and lang_tag_report.py (own-tag
share over rows whose reference has speech and whose output carries a tag; TALCS, code-switched, left out of Chinese).
usage: t34_early_check.py NAME TAG [r2]   (amphion-eval python -I; e.g. ts-overlap-t34-pt-ck4848 pt-ck4848)
r2 (README "第二轮"): the FA lines are the final gates (task 31: v12 <= 371, English TS <= 670), plus v12 miss <= 369 and
CER <= 12.84 so an over-silent model stops too; English / Spanish TS misses are printed against the start (291 / 178).
Arabic retention is t34_ar_retention.py, run next to this.
"""
import collections
import glob
import json
import os
import sys

from amphion_eval.integrations.open_audio_llm import scoring

NAME, TAG = sys.argv[1:3]
R2 = sys.argv[3:4] == ["r2"]
# README "中途检查": round 6's lines plus Portuguese < 50% (not learning) and Spanish below its gate (pt / es crossing).
TAG_FLOOR = {"Chinese": 98.97, "English": 98.47, "Spanish": 98.83, "Arabic": 50.0, "Portuguese": 50.0}
V12_FA_MAX, EN_TS_FA_MAX, ZH_ASR_MAX = (371, 670, 4.70) if R2 else (413, 788, 4.70)
V12_MISS_MAX, V12_CER_MAX = 369, 12.84  # r2 only (task 31 gates)
if R2:
    TAG_FLOOR["Arabic"] = 93.0  # r2 trains Arabic at ~25% of CE: its final gate applies already
START_MISS = {"en": 291, "es": 178}  # the start point (noctxr6-s18947), printed only

runs = []  # (lane = served model without -asr|-tsasr-PORT, eval set + data config, run dir), oldest first
for path in sorted(glob.glob(f"/workspace/data/ae-runs/{NAME}/runs/*/run.json")):
    config = json.load(open(path))["config"]
    served = config.get("served_model") or config.get("tsasr_served_model") or ""
    runs.append((served.rsplit("-", 2)[0], f"{config.get('eval_set')} {config.get('data_config')}", path.rsplit("/", 1)[0]))


def find(lane, needle):
    # a run still scoring has no summary.json yet: count it as pending
    hits = [d for l, s, d in runs if l == f"{TAG}-{lane}" and needle in s and os.path.exists(d + "/summary.json")]
    if len(hits) > 1:
        print(f"  note: {len(hits)} runs for {lane} {needle}, taking the last {hits[-1].rsplit('/', 1)[1]}")
    return hits[-1] if hits else None


def totals(run):
    total = collections.defaultdict(collections.Counter)
    for key, m in json.load(open(run + "/summary.json"))["metrics"].items():
        _, task, language = key.split("/")
        t = total[(task, language)]
        negative = m.get("negative_utterances") or 0
        t["err"] += m.get("errors") or 0
        t["ref"] += m.get("reference_units") or 0
        t["fa"] += round(negative * (m.get("false_alarm_rate") or 0))
        t["neg"] += negative
        t["miss"] += round((m["utterances"] - negative) * (m.get("miss_rate") or 0))
    return total


GROUP = {"en": "English", "english": "English", "es": "Spanish", "spanish": "Spanish",
         "pt": "Portuguese", "portuguese": "Portuguese", "ar": "Arabic", "arabic": "Arabic"}


def tags(run):
    counts = collections.defaultdict(collections.Counter)
    for line in open(run + "/predictions.jsonl", encoding="utf-8"):
        p = json.loads(line)
        if p.get("status") != "success" or p.get("task") != "asr" or p["source"].startswith("talcs@"):
            continue
        if scoring.presence_text(p.get("reference") or "") and p.get("predicted_language"):
            counts[GROUP.get(p["language"].lower(), "Chinese")][p["predicted_language"]] += 1
    return counts


stops, rows = [], []


def check(label, value, bad, line, detail=""):
    rows.append(f"  {label:26s} {value:>9s}   stop if {line:8s}{'  STOP' if bad else '  ok  '}  {detail}")
    if bad:
        stops.append(label)


asrfull, v12 = find("t31gates-asrfull", "asr-benchmark-data.yaml"), find("t31gates-core", "ts-asr-benchmark@v12")
tsen, esasr = find("t31gates-core", "ts-asr-benchmark-en@"), find("t31gates-es", "es-asr-test-data.yaml")
arasr, ptasr = find("ar-ar", "asr/ar-asr-test@"), find("pt-pt", "asr/pt-asr-test@")
tses = find("t31gates-es", "ts-asr-benchmark-es@v1")
missing = [n for n, d in [("asrfull", asrfull), ("v12", v12), ("tsen", tsen), ("esasr", esasr), ("arasr", arasr),
                          ("ptasr", ptasr)] if d is None]
if asrfull:
    t = totals(asrfull)[("asr", "Chinese")]
    zh = 100 * t["err"] / max(t["ref"], 1)
    check("Chinese plain ASR CER", f"{zh:.2f}", zh > ZH_ASR_MAX, f"> {ZH_ASR_MAX}")
if v12:
    t = totals(v12)[("ts_asr", "zh")]
    check("v12 false alarms", f"{t['fa']}/{t['neg']}", t["fa"] > V12_FA_MAX, f"> {V12_FA_MAX}")
    if R2:
        check("v12 misses", f"{t['miss']}", t["miss"] > V12_MISS_MAX, f"> {V12_MISS_MAX}")
        cer = 100 * t["err"] / max(t["ref"], 1)
        check("v12 CER", f"{cer:.2f}", cer > V12_CER_MAX, f"> {V12_CER_MAX}")
if tsen:
    t = totals(tsen)[("ts_asr", "en")]
    check("English TS false alarms", f"{t['fa']}/{t['neg']}", t["fa"] > EN_TS_FA_MAX, f"> {EN_TS_FA_MAX}",
          f"misses {t['miss']} (start {START_MISS['en']})")
if tses and R2:
    t = totals(tses)[("ts_asr", "es")]
    rows.append(f"  {'Spanish TS v1':26s} FA {t['fa']}/{t['neg']}, misses {t['miss']} (start FA 203, misses {START_MISS['es']}), printed only")
for run, langs in [(asrfull, ("Chinese", "English")), (esasr, ("Spanish",)), (arasr, ("Arabic",)),
                   (ptasr, ("Portuguese",))]:
    if not run:
        continue
    counts = tags(run)
    for lang in langs:
        c = counts[lang]; n = sum(c.values()); share = 100 * c[lang] / max(n, 1)
        wrong = ", ".join(f"{k} {v}" for k, v in c.most_common(3) if k != lang)
        check(f"{lang} own tag", f"{share:.2f}%", share < TAG_FLOOR[lang], f"< {TAG_FLOOR[lang]}",
              f"of {n}; other: {wrong or 'none'}")
print(f"== {NAME} {TAG}")
print("\n".join(rows))
print(f"  pending runs: {', '.join(missing)}" if missing else "  all runs present")
print("  verdict:", f"STOP ({', '.join(stops)})" if stops else ("no stop line crossed" + (" so far" if missing else "")))
