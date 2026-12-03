#!/usr/bin/env bash
# tasks/34 ACP 1-node job: the Portuguese part of the stage-3 gate (README "完成条件") for one cached model, on the stack
# of job_t32_gate_ar.sh (shared/pack-mtp-cap, pinned amphion-eval ca7d87f / scoring v6, no prediction reuse), with d9's
# Portuguese suites (configs/pt-templates, from data/amphiondata/pt-benchmarks-20261117/eval-templates):
#   GPUs 0-1: pt-asr-test (language tag, WER CV / FLEURS / MLS), cross-lingual enrollment | 2-3: hotword-bench-pt,
#   TS hotwords | 4-5: ts-asr-benchmark-pt v2 (with the v1 splits) | 6-7: asr-babble-bench-pt
# The task 31 gates, the Arabic suites and the 27 delivery suites of the same model run as their own 1-node jobs.
# usage: job_t34_gate_pt.sh NAME TAG [SUB]   (logs under /workspace/data/ts-overlap-20261119/SUB/gate-TAG/logs, SUB
# default task34-stage3-pt)
set -u; umask 000
NAME=$1; T=$2; SUB=${3:-task34-stage3-pt}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
O=/workspace/data/ts-overlap-20261119/$SUB/gate-$T; L=$O/logs
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
echo "node ip $(hostname -I) $(date -u +%FT%TZ)" > $L/node-0.txt
for _ in $(seq 120); do [ -f $O/wandb-ready ] && break; sleep 20; done
[ -f $O/wandb-ready ] || { echo "no wandb-ready flag $(date -u +%FT%TZ)" >> $L/status.txt; exit 3; }
for _ in $(seq 90); do bash $AEM fetch $NAME > /dev/null 2>&1 && break; sleep 60; done
bash $AEM fetch $NAME > /dev/null 2>&1 || { echo "$NAME not cached $(date -u +%FT%TZ)" >> $L/status.txt; exit 3; }
export PACK=$E/shared/pack-mtp-cap AE_ENV=/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv NO_REUSE=1
export WB_PROXY=http://10.119.18.112:17922
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
cd $E; st start
TEMPLATES=$E/configs/pt-templates bash scripts/eval_lanes.sh $NAME $T-pt 0 19850 \
  "pt/ptasr pt/xlpt" "pt/pthw pt/tshotpt" "pt/tsptv2" "pt/ptbab" > $L/eval-pt.log 2>&1
st "pt rc=$?"; st done
