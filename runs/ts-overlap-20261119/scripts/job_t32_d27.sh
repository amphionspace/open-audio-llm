#!/usr/bin/env bash
# tasks/32 G3 ACP 1-node job: the 27 delivery suites (configs/d27-templates, make_d27_templates.py) for one cached model on
# the gate's stack (shared/pack-mtp-cap, pinned amphion-eval ca7d87f / scoring v6, no prediction reuse), compared S2 vs
# S2-noctx afterwards. Four lanes by the 11.17 runs' sizes: asr-benchmark (253k items) | hotword-bench (265k) | the TS
# suites (~105k) | the other ASR suites (~110k).
# The model may still be on its way into the ae cache when the node starts; the job waits for it (up to 90 min).
# W&B through the dev-machine forwarder 10.119.18.112:17922 once job_t31_gate_submit.sh has admitted this node.
# usage: job_t32_d27.sh NAME TAG [SUB]   (logs under /workspace/data/ts-overlap-20261119/SUB/gate-TAG/logs, SUB default
# task32-stage2)
set -u; umask 000
NAME=$1; T=$2; SUB=${3:-task32-stage2}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
O=/workspace/data/ts-overlap-20261119/$SUB/gate-$T; L=$O/logs
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
echo "node ip $(hostname -I) $(date -u +%FT%TZ)" > $L/node-0.txt
for _ in $(seq 120); do [ -f $O/wandb-ready ] && break; sleep 20; done
[ -f $O/wandb-ready ] || { echo "no wandb-ready flag $(date -u +%FT%TZ)" >> $L/status.txt; exit 3; }
for _ in $(seq 90); do bash $AEM fetch $NAME > /dev/null 2>&1 && break; sleep 60; done
bash $AEM fetch $NAME > /dev/null 2>&1 || { echo "$NAME not cached $(date -u +%FT%TZ)" >> $L/status.txt; exit 3; }
export PACK=$E/shared/pack-mtp-cap AE_ENV=/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv NO_REUSE=1
export WB_PROXY=http://10.119.18.112:17922 TEMPLATES=$E/configs/d27-templates
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
cd $E; st start
bash scripts/eval_lanes.sh $NAME $T 0 19800 "d27/asr-benchmark" "d27/hotword-bench" \
  "d27/ts-hotwords d27/ts-en d27/ts-es-v2 d27/ts-es-v1 d27/first-other d27/ctx-v1 d27/crosslingual d27/crosslingual-en d27/scene-ts d27/crosslingual-es d27/customer-ts" \
  "d27/v12 d27/es-asr d27/police d27/ts-hotwords-es d27/hotword-bench-es d27/babble4 d27/scene-asr d27/police-single d27/babble3 d27/babble-es d27/chime4 d27/customer-hotwords d27/customer-asr d27/badcase" \
  > $L/eval-d27.log 2>&1
st "d27 rc=$?"; st done
