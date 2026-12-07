#!/usr/bin/env bash
# tasks/31: the stage-1 gate of job_t31_gate.sh (same stack, suites, scoring and log dir) on dev-machine GPUs 0-5, for
# the step-30k gate: the ACP node it would have taken runs S2-noctx (tasks/32) instead. Three lanes, by the step-20k
# gate's durations (asrfull 71 min | core 23 + scene 6 | es 17 + meeting 33), plus ctx-v2 (oal-ctx-grpo
# zh-ctx-mainline-pair-20261127 suite) after scene: the stage-1 reference of tasks/32 G1/G2 if S2-noctx falls through.
# W&B through the local proxy. usage (dev machine, background): dev_t31_gate.sh NAME TAG
set -u; umask 002
NAME=$1; T=$2
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
O=/workspace/data/ts-overlap-20261119/task31-stage1/gate-$T; L=$O/logs; mkdir -p $L
G=/workspace/workspace/mingdong/repo/oal-grpo/runs/amphionasr2-grpo-20261101/configs
C=/workspace/workspace/mingdong/repo/oal-ctx-grpo/runs/zh-ctx-mainline-pair-20261127/configs
echo "dev machine $(hostname) GPUs 0-5 $(date -u +%FT%TZ)" > $L/node-0.txt
export PACK=$E/shared/pack-mtp-cap AE_ENV=/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv NO_REUSE=1
export WB_PROXY=http://127.0.0.1:7890
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
# GPUs 0-5 may still be lent out (d9 until 21:40Z): vLLM aborts when another process frees memory while it profiles.
for _ in $(seq 60); do
  [ $(nvidia-smi -i 0,1,2,3,4,5 --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l) = 0 ] && break
  [ -f $L/waited-gpus ] || { touch $L/waited-gpus; st "waiting for GPUs 0-5"; }; sleep 30
done
cd $E; st start
( TEMPLATES=$G bash scripts/eval_lanes.sh $NAME $T-asrfull 0 19800 "eval-v18avg3-ckpt400-asrfull/asrfull" > $L/eval-asrfull.log 2>&1
  st "asrfull rc=$?" ) &
( TEMPLATES=$G bash scripts/eval_lanes.sh $NAME $T-core 2 19810 \
    "eval-sumfull-es116-core/v12 eval-sumfull-es116-core/tsen eval-sumfull-es116-core/custts" > $L/eval-core.log 2>&1; st "core rc=$?"
  TEMPLATES=$E/configs bash scripts/eval_lanes.sh $NAME $T-scene 2 19820 "eval-cand-soup/scene-asr-asronly-data" > $L/eval-scene.log 2>&1
  st "scene rc=$?"
  TEMPLATES=$C bash scripts/eval_lanes.sh $NAME $T-ctxv2 2 19830 "eval-k0grpo-avg3/context-correction-v2" > $L/eval-ctxv2.log 2>&1
  st "ctxv2 rc=$?" ) &
( TEMPLATES=$G bash scripts/eval_lanes.sh $NAME $T-es 4 19840 "eval-v18a-es116inc/esasr eval-v18a-es116inc/tses" > $L/eval-es.log 2>&1
  st "es rc=$?"
  TEMPLATES=$E/configs/meeting-bench CATALOG=/workspace/data/registry/catalog bash scripts/eval_lanes.sh $NAME $T-meeting 4 19850 \
    "meeting/a4ramc meeting/alibase meeting/alinear meeting/alisnr" > $L/eval-meeting.log 2>&1; st "meeting rc=$?" ) &
wait; st done
