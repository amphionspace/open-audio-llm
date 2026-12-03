#!/usr/bin/env bash
# tasks/32 ACP 1-node job: the Arabic part of the stage-2 gate (README "完成条件") for one cached model, plus ctx-v2 for
# G1 / G2, on the stack of job_t31_gate.sh (shared/pack-mtp-cap, pinned amphion-eval ca7d87f / scoring v6, no prediction
# reuse). The task 31 gates of the same model run as a second 1-node job (job_t31_gate.sh NAME TAG task32-stage2).
#   GPUs 0-5: ar-asr-test (language tag, WER CV / FLEURS / MGB-2), cross-lingual enrollment, hotwords | Arabic TS v1,
#   TS hotwords | Arabic TS v2, babble (the task 30 suites, configs/ar-templates)   GPUs 6-7: ctx-v2 (oal-ctx-grpo
#   zh-ctx-mainline-pair-20261127 suite, read by ctx_g12.py)
# The model may still be on its way into the ae cache when the node starts; the job waits for it (up to 90 min).
# W&B through the dev-machine forwarder 10.119.18.112:17922 once job_t31_gate_submit.sh has admitted this node.
# usage: job_t32_gate_ar.sh NAME TAG [SUB]   (logs under /workspace/data/ts-overlap-20261119/SUB/gate-TAG/logs, SUB
# default task32-stage2)
set -u; umask 000
NAME=$1; T=$2; SUB=${3:-task32-stage2}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
O=/workspace/data/ts-overlap-20261119/$SUB/gate-$T; L=$O/logs
C=/workspace/workspace/mingdong/repo/oal-ctx-grpo/runs/zh-ctx-mainline-pair-20261127/configs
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
( TEMPLATES=$E/configs/ar-templates bash scripts/eval_lanes.sh $NAME $T-ar 0 19750 \
    "ar/arasr ar/xlar ar/arhw" "ar/tsarv1 ar/tsarhot" "ar/tsarv2 ar/arbab" > $L/eval-ar.log 2>&1; st "ar rc=$?" ) &
( TEMPLATES=$C bash scripts/eval_lanes.sh $NAME $T-ctxv2 6 19790 "eval-k0grpo-avg3/context-correction-v2" > $L/eval-ctxv2.log 2>&1
  st "ctxv2 rc=$?" ) &
wait; st done
