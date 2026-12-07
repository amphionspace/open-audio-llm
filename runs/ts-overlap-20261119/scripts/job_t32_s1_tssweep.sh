#!/usr/bin/env bash
# tasks/32 white-box (12-05), ACP 1 node: ctx-v1 and first-other on stage-1 checkpoints before task 31 step 30k, to find
# which stage-1 change brought the two TS regressions (step 30k: ctx-v1 synthetic-TS "absent" 11.2% -> 20.1%,
# first-other wrong speaker 4.00% -> 6.64%). Gate stack (shared/pack-mtp-cap, no MTP, ae ca7d87f / v6, no reuse).
# usage: job_t32_s1_tssweep.sh _ TAG [SUB]
set -u; umask 000
T=$2; SUB=${3:-task32-stage2}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
L=/workspace/data/ts-overlap-20261119/$SUB/gate-$T/logs
echo "node ip $(hostname -I) $(date -u +%FT%TZ)" > $L/node-0.txt
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
export PACK=$E/shared/pack-mtp-cap TEMPLATES=$E/configs/d27-templates NO_REUSE=1 WB_PROXY=http://10.119.18.112:17922
export AE_ENV=/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv
cd $E; st start; i=0
for m in ts-overlap-t29simnegasr-s10000 ts-overlap-t29simnegasr-s30000 ts-overlap-encreplay001-s30000 ts-overlap-t31-dialog-s20000; do
  ( sleep $((30*i)); bash scripts/eval_lanes.sh $m $T-$i $((2*i)) $((19800+20*i)) "d27/ctx-v1 d27/first-other" > $L/eval-$i.log 2>&1; st "$m rc=$?" ) &
  i=$((i+1)); done
wait; st done
