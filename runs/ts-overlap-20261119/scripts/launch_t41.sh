#!/usr/bin/env bash
# tasks/41 (README "两个方案", copy of launch_t39.sh): launch one arm's configs/train-t41-<arm>.yaml on one ACP node,
# its early check on the dev machine (t41_early_check.sh, first checkpoint) and its final gate v3:
# 1. submit; admit its pods on the W&B forwarder in the background (training never waits on W&B);
# 2. 800 steps before the end, submit the delivery gate v3 (job_dv3_submit.sh; it waits up to 90 min for the model in the
#    ae cache) and cache the last checkpoint as ts-overlap-t41-<arm>-s<steps> once export() has put it in place.
# usage (dev machine, background, through task37-round9/plainenv.sh): launch_t41.sh real|syn   (log: task41-round11/launch-<arm>.log)
set -u; umask 002
ARM=$1
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; K=/workspace/data/ts-overlap-20261119/task41-round11
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
case $ARM in real|syn) ;; *) echo "arm real|syn"; exit 2 ;; esac
CFG=train-t41-$ARM.yaml; AD=attempts-$ARM
N=$(grep -oE '^  steps: [0-9]+' $E/configs/$CFG | grep -oE '[0-9]+'); Q=$((N - 800)); CK=$K/$ARM/checkpoints
NAME=ts-overlap-t41-$ARM-s$N
log() { echo "$1 $(date -u +%FT%TZ)"; }
cd /workspace/workspace/mingdong/repo/oal-clean-teacher
PYTHONPATH=$E/shared/code-v7/src timeout 400 $PY -m open_audio_llm.cli train --config $E/configs/$CFG 2>&1 \
  | grep -v -i "secret\|access_key" | tail -2
A=$(ls -d $E/tasks/41-round11/$AD/[0-9]* | tail -1)
grep -q '"execution": "submitted"' $A/status.json || { log "not submitted ($A)"; exit 1; }
grep -q "configs/$CFG" $A/status.json || { log "latest attempt $A is not $CFG"; exit 1; }
log "submitted $A"
bash $E/scripts/job_t32_admit.sh $A > /dev/null 2>&1 &
bash $E/scripts/t41_early_check.sh $ARM > /dev/null 2>&1 &
until [ "$(grep -oE '^step [0-9]+/' $A/logs/process.log 2>/dev/null | tail -1 | grep -oE '[0-9]+')" -ge $Q ] 2>/dev/null; do sleep 120; done
log "submit gate v3 t41$ARM-s$N"
bash $E/scripts/job_dv3_submit.sh $NAME t41$ARM-s$N task41-round11
C=$CK/checkpoint-$N
until [ -f $C/model.safetensors ]; do sleep 60; done
OUT=$(bash $AEM stage 2>/dev/null | tail -1); [ -d "$OUT" ] || { log "no stage dir"; exit 2; }
for f in $C/*; do [ -f "$f" ] && [ ! -L "$f" ] && cp -p "$f" $OUT/; done
cmp $C/model.safetensors $OUT/model.safetensors || { log "copy differs"; exit 2; }
bash $AEM put --name $NAME $OUT 2>&1 | grep -v -i "secret\|access_key" | tail -2
bash $AEM fetch $NAME > /dev/null 2>&1 && log "cached $NAME" || log "fetch $NAME failed"
wait; log done
