#!/usr/bin/env bash
# tasks/31 output-cap check on the dev machine: task 29 step 30k and 11.17 on the four plain-ASR sets where step 30k hit
# the 512-token limit (configs/output-cap-check/capcheck), served by shared/pack-mtp-cap (pack-mtp + runtime/output_cap.py,
# max_tokens <= 48 + 20 x audio seconds), everything else as the delivery gate (eval_lanes.sh, no MTP, shared
# amphion-eval env; prediction reuse off, or the evaluator answers from the uncapped runs). output_cap_report.py then pairs each prediction with the model's task 29 gate run (pack-mtp, no cap).
# Models must already be in the local cache (unsetting no_proxy breaks the COS fetch).  usage: job_t31_capcheck.sh
set -u; umask 000
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
L=/workspace/data/ts-overlap-20261119/task31-stage1/logs; mkdir -p $L; cd $E; unset no_proxy NO_PROXY
export PACK=$E/shared/pack-mtp-cap TEMPLATES=$E/configs/output-cap-check WB_PROXY=http://127.0.0.1:7890 NO_REUSE=1
run() { bash scripts/eval_lanes.sh $1 $2-capcheck $3 $4 "capcheck/capcheck" > $L/eval-capcheck-$2.log 2>&1; echo "$2 rc=$? $(date -u +%FT%TZ)" >> $L/eval-capcheck.txt; }
echo "start $(date -u +%FT%TZ)" > $L/eval-capcheck.txt
run ts-overlap-t29simnegasr-s30000 s30k 2 19950 & a=$!
run whitebox-merge-v18a-es116inc r1117 4 19960 & b=$!
wait $a $b; echo "done $(date -u +%FT%TZ)" >> $L/eval-capcheck.txt
