#!/usr/bin/env bash
# tasks/31 -> 32 hand-off on the dev machine, run once stage 1 (pt-3vgbtyn4) has ended with train rc=0 on both nodes:
# 1. export step 30k (audio tower only over 11.17, export_e2e_ckpt.py) and put it in the ae cache as ts-overlap-t31-dialog-s30000;
# 2. build the stage-2 start dir base-t31-dialog-s30000 = a copy of that entry + mtp -> the 11.17 package's mtp/ (cmp-checked;
#    train-t32-stage2.yaml points init_model and export_base at it);
# 3. submit stage 2 (configs/train-t32-stage2.yaml, 2 nodes) and admit its pods on the W&B forwarder (job_t32_admit.sh);
# 4. submit the step-30k gate (job_t31_gate_submit.sh, 1 node; it queues until a node is free).
# Stage 2 starts before the gate result: the nodes would sit idle for the gate's ~1.5 h otherwise; a failed gate stops it.
# usage (dev machine, background): launch_t32_after_t31.sh
set -eu; umask 002
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh; PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
BASE1117=/workspace/data/ae-state/model-cache/entries/model-afea989da22b77adc0ce9365
MTP=/workspace/data/packages/amphionasr-1.7b-v3-v18aes-mtp-candidate/model/mtp
CK=$D/task31-stage1/dialog/ckpt/step30000.pt; NAME=ts-overlap-t31-dialog-s30000; B=$D/task32-stage2/base-t31-dialog-s30000
log() { echo "$1 $(date -u +%FT%TZ)"; }
grep -q "train rc=0" $D/task31-stage1/dialog/logs/node-0.txt && grep -q "train rc=0" $D/task31-stage1/dialog/logs/node-1.txt \
  || { log "stage 1 has not ended with rc=0 on both nodes"; exit 2; }
[ -f $CK ] || { log "no $CK"; exit 2; }
OUT=$(bash $AEM stage 2>/dev/null | tail -1); [ -d "$OUT" ] || { log "no stage dir"; exit 2; }
$PY -I $E/scripts/export_e2e_ckpt.py $BASE1117 $CK $OUT thinker.audio_tower.
bash $AEM put --name $NAME $OUT 2>&1 | grep -v -i "secret\|access_key" | tail -2
M=$(bash $AEM fetch $NAME 2>/dev/null | tail -1); [ -f $M/model.safetensors ] || { log "fetch $NAME failed"; exit 2; }
log "exported $NAME = $M"
mkdir -p $B; cp -p $M/* $B/; chmod u+w $B/*; ln -sfn $MTP $B/mtp
cmp $M/model.safetensors $B/model.safetensors
echo "copied from $M (ae cache $NAME) + mtp -> $MTP $(date -u +%FT%TZ)" > $B/SOURCE.txt
log "start dir $B"
cd /workspace/workspace/mingdong/repo/oal-clean-teacher
PYTHONPATH=$E/shared/code-v5/src timeout 400 $PY -m open_audio_llm.cli train --config $E/configs/train-t32-stage2.yaml 2>&1 \
  | grep -v -i "secret\|access_key" | tail -2
A=$(ls -d $E/tasks/32-stage2-llm-arabic/attempts/[0-9]* | tail -1)
grep -q '"execution": "submitted"' $A/status.json || { log "stage 2 not submitted ($A)"; exit 1; }
bash $E/scripts/job_t32_admit.sh $A &
bash $E/scripts/job_t31_gate_submit.sh $NAME dialog-s30000
wait; log "hand-off done ($A)"
