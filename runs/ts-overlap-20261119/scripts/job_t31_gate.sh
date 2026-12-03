#!/usr/bin/env bash
# tasks/31 ACP 1-node job: the stage-1 gate (README "完成条件") for one cached model, on the stack and suites of the 11.17
# baseline (job_t31_baseline.sh): served by shared/pack-mtp-cap, scored by the pinned amphion-eval ca7d87f (scoring v6,
# AE_ENV), prediction reuse off. Four lanes on the 8 GPUs, laid out by the baseline's durations (asrfull 80 min, the rest
# 25-35 min each): asrfull | v12 tsen custts, then scene-asr | esasr tses | the four meeting suites.
# W&B goes through the dev-machine forwarder 10.119.18.112:17922, which admits this node once its IP is added (wandb-ready,
# raised by job_t31_gate_submit.sh). Language tags are read afterwards from the asrfull and esasr runs (lang_tag_report.py).
# tasks/32 runs the same gate on its stage-2 models (SUB task32-stage2); there the model may still be on its way into the
# ae cache when the node starts, so the job waits for it (up to 90 min).
# usage: job_t31_gate.sh NAME TAG [SUB]   (logs under /workspace/data/ts-overlap-20261119/SUB/gate-TAG/logs, SUB
# default task31-stage1)
set -u; umask 000
NAME=$1; T=$2; SUB=${3:-task31-stage1}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
O=/workspace/data/ts-overlap-20261119/$SUB/gate-$T; L=$O/logs
G=/workspace/workspace/mingdong/repo/oal-grpo/runs/amphionasr2-grpo-20261101/configs
echo "node ip $(hostname -I) $(date -u +%FT%TZ)" > $L/node-0.txt
for _ in $(seq 120); do [ -f $O/wandb-ready ] && break; sleep 20; done
[ -f $O/wandb-ready ] || { echo "no wandb-ready flag $(date -u +%FT%TZ)" >> $L/status.txt; exit 3; }
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
for _ in $(seq 90); do bash $AEM fetch $NAME > /dev/null 2>&1 && break; sleep 60; done
bash $AEM fetch $NAME > /dev/null 2>&1 || { echo "$NAME not cached $(date -u +%FT%TZ)" >> $L/status.txt; exit 3; }
export PACK=$E/shared/pack-mtp-cap AE_ENV=/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv NO_REUSE=1
export WB_PROXY=http://10.119.18.112:17922
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
cd $E; st start
( TEMPLATES=$G bash scripts/eval_lanes.sh $NAME $T-asrfull 0 19700 "eval-v18avg3-ckpt400-asrfull/asrfull" > $L/eval-asrfull.log 2>&1
  st "asrfull rc=$?" ) &
( TEMPLATES=$G bash scripts/eval_lanes.sh $NAME $T-core 2 19710 \
    "eval-sumfull-es116-core/v12 eval-sumfull-es116-core/tsen eval-sumfull-es116-core/custts" > $L/eval-core.log 2>&1; st "core rc=$?"
  TEMPLATES=$E/configs bash scripts/eval_lanes.sh $NAME $T-scene 2 19720 "eval-cand-soup/scene-asr-asronly-data" > $L/eval-scene.log 2>&1
  st "scene rc=$?" ) &
( TEMPLATES=$G bash scripts/eval_lanes.sh $NAME $T-es 4 19730 "eval-v18a-es116inc/esasr eval-v18a-es116inc/tses" > $L/eval-es.log 2>&1
  st "es rc=$?" ) &
( TEMPLATES=$E/configs/meeting-bench CATALOG=/workspace/data/registry/catalog bash scripts/eval_lanes.sh $NAME $T-meeting 6 19740 \
    "meeting/a4ramc meeting/alibase meeting/alinear meeting/alisnr" > $L/eval-meeting.log 2>&1; st "meeting rc=$?" ) &
wait; st done
