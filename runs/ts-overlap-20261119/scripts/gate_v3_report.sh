#!/usr/bin/env bash
# Delivery-v3 gate report (configs/delivery-v3, amphion-eval 84a4540 / protocol 7): the items of final_r10.sh on the
# v3 runs of 11.17 (r1117), 12.05 (r1205) and a candidate, runs found per eval set by v3_runs.py. Thresholds: see the
# delivery-v3 table in tasks/39-round10/README.md. Dropped from final_r10.sh: the v12 overlap bootstrap (v12 is gone),
# t34_ar_retention.py / t34_pt_report.py (they read the old suite names; the Arabic and Portuguese suites are in the
# G3 table against 12.05 and in pt-ts.txt), the plain-ASR bootstrap and the English decomposition (diagnostics).
# usage: [SKIP_G3=1] gate_v3_report.sh CAND_NAME:TAG OUT_DIR   (e.g. ts-overlap-t32-noctxr7-s19332:r1205b .../delivery-v3/noise)
set -u
CAND=$1; O=$2; mkdir -p $O; cd $O
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
PY=$D/ae-84a4540-venv/bin/python; S=$E/scripts; A=/workspace/data/ae-runs
B=whitebox-merge-v18a-es116inc:r1117; N=ts-overlap-t32-noctxr7-s19332:r1205
for x in "r1117 $B" "r1205 $N" "cand $CAND"; do set -- $x; [ -s runs-$1.txt ] || $PY -I $S/v3_runs.py $2 > runs-$1.txt; done
grep MISSING runs-r1117.txt runs-r1205.txt runs-cand.txt | grep -v ':lsm/' && { echo "missing runs (above)"; exit 3; }
r() { awk -v k=$2 '$1==k{print $2}' runs-$1.txt; }       # r MODEL SUITE -> run dir
rs() { local m=$1 out=; shift; for s in "$@"; do out+="${out:+,}$(r $m $s)"; done; echo $out; }
MT="meeting/a4ramc meeting/alibase meeting/alinear meeting/alisnr"
echo "== TS items and badcase v4"; python3 -I $S/v3_ts_items.py r1117=runs-r1117.txt r1205=runs-r1205.txt cand=runs-cand.txt > ts-items.txt 2>&1
echo "== nonspeech gate (blank stratum, vs 11.17)"
for m in r1205 cand; do echo "-- $m"; python3 -I $S/t34_nonspeech_gate.py $E/tasks/34-stage3-llm-portuguese/cause-1204/gigaspeech-test-empty-strata-v1.tsv \
  --plain $(r $m d27/asr-benchmark | sed "s#^$A/##") $(r r1117 d27/asr-benchmark | sed "s#^$A/##") \
  --hotword $(r $m d27/hotword-bench | sed "s#^$A/##") $(r r1117 d27/hotword-bench | sed "s#^$A/##"); done > nonspeech-gate.txt 2>&1
echo "== meeting"; $PY -I $S/meeting_fa_report.py --model r1117=$(rs r1117 $MT) --model r1205=$(rs r1205 $MT) --model cand=$(rs cand $MT) \
  --records /workspace/data/datasets/ts_asr_real/versions/meeting-v5-20261125 --out meeting.json > meeting.txt 2>&1; echo "meeting rc=$?"
echo "== plain ASR zh/en"; python3 -I $S/summary_compare.py r1117,r1205,cand $(for m in r1117 r1205 cand; do basename $(r $m d27/asr-benchmark); done) 2>&1 \
  | grep -E "^\('asr', '(Chinese|English)'\)" > plainasr.txt
echo "== language tags"; $PY -I $S/lang_tag_report.py r1117=$(rs r1117 d27/asr-benchmark d27/es-asr) r1205=$(rs r1205 d27/asr-benchmark d27/es-asr) \
  cand=$(rs cand d27/asr-benchmark d27/es-asr) > lang-tags.txt 2>&1
echo "== es / pt / ar plain ASR, tags"; python3 -I - $(for m in r1117 r1205 cand; do echo $m $(r $m d27/es-asr) $(r $m pt/ptasr) $(r $m ar/arasr); done) <<'PY' > other-asr.txt 2>&1
import json, sys
a = sys.argv[1:]
for i in range(0, len(a), 4):
    name, *runs = a[i:i + 4]
    for suite, run, tag in zip(("es-asr", "pt-asr-test", "ar-asr-test"), runs, ("Spanish", "Portuguese", "Arabic")):
        m = json.load(open(run + "/summary.json"))["metrics"]
        e = sum(v["errors"] for k, v in m.items() if "/asr/" in k); ref = sum(v["reference_units"] for k, v in m.items() if "/asr/" in k)
        t = n = 0
        for l in open(run + "/predictions.jsonl"):
            p = json.loads(l)
            if p.get("task") == "asr": n += 1; t += p.get("predicted_language") == tag
        print(f"{name:6s} {suite:12s} WER {100 * e / ref:8.4f}  tagged {tag} {100 * t / n:6.2f}% ({t}/{n})")
PY
echo "== Portuguese TS (pooled, as summary_compare.py)"; for s in pt/tspt pt/xlpt; do python3 -I $S/summary_compare.py r1117,r1205,cand \
  $(for m in r1117 r1205 cand; do basename $(r $m $s); done) 2>&1 | grep "^('ts_asr" | sed "s#^#$s #"; done > pt-ts.txt
echo "== scene"; $PY -I $S/sceneasr_drop_pairs.py /workspace/workspace/mingdong/repo/oal-ctx-grpo/runs/zh-ctx-grpo-20261120/scripts \
  r1117=$(r r1117 d27/scene-asr) r1205=$(r r1205 d27/scene-asr) cand=$(r cand d27/scene-asr) 2>&1 | tail -5 > sceneasr-drops.txt
echo "== zh norms"; $PY -I $D/task32-stage2/report-r6/zh_norms.py r1117=$(r r1117 d27/asr-benchmark)/predictions.jsonl \
  r1205=$(r r1205 d27/asr-benchmark)/predictions.jsonl cand=$(r cand d27/asr-benchmark)/predictions.jsonl > zh-norms.txt 2>&1
[ "${SKIP_G3:-0}" = 1 ] || { echo "== G3 vs 12.05"; $PY -I $S/g3_compare_v3.py $N $CAND $O/g3 > g3.log 2>&1; echo "g3 rc=$?"; head -1 g3.log; }
echo ALLDONE
