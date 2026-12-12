#!/usr/bin/env bash
# tasks/42 (README "修法验证", from launch_t41.sh): launch one arm's configs/train-t42-<arm>.yaml on one ACP node:
# 1. submit; admit its pods on the W&B forwarder in the background (training never waits on W&B);
# 2. first checkpoint (25%): Tdtech badcase v4 incl. owner mode on a 4-GPU ACP node (job_t42_lineage_submit.sh, MODEL_DIR);
# 3. 800 steps before the end, submit the delivery gate v3 (job_dv3_submit.sh) and cache the last checkpoint as
#    ts-overlap-t42-<arm>-s<steps>.
# usage (dev machine, background, through task37-round9/plainenv.sh): launch_t42.sh nodlg|pairdlg   (log: task42-rootcause/launch-<arm>.log)
set -u; umask 002
ARM=$1
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; K=/workspace/data/ts-overlap-20261119/task42-rootcause
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
case $ARM in nodlg|pairdlg) ;; *) echo "arm nodlg|pairdlg"; exit 2 ;; esac
CFG=train-t42-$ARM.yaml; AD=attempts-$ARM
N=$(grep -oE '^  steps: [0-9]+' $E/configs/$CFG | grep -oE '[0-9]+'); Q=$((N - 800)); CK=$K/$ARM/checkpoints
NAME=ts-overlap-t42-$ARM-s$N
log() { echo "$1 $(date -u +%FT%TZ)"; }
cd /workspace/workspace/mingdong/repo/oal-clean-teacher
PYTHONPATH=$E/shared/code-v7/src timeout 400 $PY -m open_audio_llm.cli train --config $E/configs/$CFG 2>&1 \
  | grep -v -i "secret\|access_key" | tail -2
A=$(ls -d $E/tasks/42-leak-rootcause/$AD/[0-9]* | tail -1)
grep -q '"execution": "submitted"' $A/status.json || { log "not submitted ($A)"; exit 1; }
grep -q "configs/$CFG" $A/status.json || { log "latest attempt $A is not $CFG"; exit 1; }
log "submitted $A"
bash $E/scripts/job_t32_admit.sh $A > /dev/null 2>&1 &
( until C1=$(ls -d $CK/checkpoint-* 2>/dev/null | sort -t- -k2 -n | head -1) && [ -f "$C1/model.safetensors" ]; do sleep 120; done
  sleep 60; log "first checkpoint $C1"
  SPEC=N3lS.Ii.I60.4 bash $E/scripts/job_t42_lineage_submit.sh $ARM-early $ARM-ck${C1##*-}=$C1 ) &
until [ "$(grep -oE '^step [0-9]+/' $A/logs/process.log 2>/dev/null | tail -1 | grep -oE '[0-9]+')" -ge $Q ] 2>/dev/null; do sleep 120; done
log "submit gate v3 t42$ARM-s$N"
bash $E/scripts/job_dv3_submit.sh $NAME t42$ARM-s$N task42-rootcause
C=$CK/checkpoint-$N
until [ -f $C/model.safetensors ]; do sleep 60; done
OUT=$(bash $AEM stage 2>/dev/null | tail -1); [ -d "$OUT" ] || { log "no stage dir"; exit 2; }
for f in $C/*; do [ -f "$f" ] && [ ! -L "$f" ] && cp -p "$f" $OUT/; done
cmp $C/model.safetensors $OUT/model.safetensors || { log "copy differs"; exit 2; }
bash $AEM put --name $NAME $OUT 2>&1 | grep -v -i "secret\|access_key" | tail -2
bash $AEM fetch $NAME > /dev/null 2>&1 && log "cached $NAME" || log "fetch $NAME failed"
wait; log done
