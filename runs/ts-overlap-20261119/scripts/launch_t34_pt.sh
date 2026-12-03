#!/usr/bin/env bash
# tasks/34 (stage 3, Portuguese): launch configs/train-t34-stage3-pt.yaml on one ACP node and queue its gates, as
# launch_t32_allspk.sh does for tasks/32's arms:
# 1. wait for the CE and replay preflights (job_t32_preflight.sh t34pt) to pass;
# 2. submit; admit its pods on the W&B forwarder (job_t32_admit.sh);
# 3. at step 4,148 queue the early check of checkpoint-4848 (task 31 gates, Arabic, Portuguese; README "中途检查"),
#    at step 18,593 the final gate of checkpoint-19393 (+ the 27 delivery suites for the comparison with the start point).
# usage (dev machine, background): launch_t34_pt.sh   (log: task34-stage3-pt/launch.log)
set -u; umask 002
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; K=/workspace/data/ts-overlap-20261119/task34-stage3-pt
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
CFG=train-t34-stage3-pt.yaml; CK=$K/checkpoints; N=19393; C1=4848; Q1=4148; Q2=18593
log() { echo "$1 $(date -u +%FT%TZ)"; }
for PF in t34-ce-pt t34-replay-pt; do
  until grep -q "^$PF rc=" $K/preflight/status.txt 2>/dev/null; do sleep 60; done
  grep -q "^$PF rc=0" $K/preflight/status.txt || { log "$PF preflight failed"; exit 2; }
done
log "preflights passed"
cd /workspace/workspace/mingdong/repo/oal-clean-teacher
PYTHONPATH=$E/shared/code-v5/src timeout 400 $PY -m open_audio_llm.cli train --config $E/configs/$CFG 2>&1 \
  | grep -v -i "secret\|access_key" | tail -2
A=$(ls -d $E/tasks/34-stage3-llm-portuguese/attempts/[0-9]* | tail -1)
grep -q '"execution": "submitted"' $A/status.json || { log "not submitted ($A)"; exit 1; }
log "submitted $A"
bash $E/scripts/job_t32_admit.sh $A; log "admitted $A"
at_step() {  # wait until the training log reaches step $1
  until [ "$(grep -oE '^step [0-9]+/' $A/logs/process.log 2>/dev/null | tail -1 | grep -oE '[0-9]+')" -ge $1 ] 2>/dev/null; do sleep 120; done; }
at_step $Q1; log "queue early check pt-ck$C1"
bash $E/scripts/launch_t32_gate.sh $CK $C1 ts-overlap-t34-pt-ck$C1 pt-ck$C1 "t31gates ar pt" task34-stage3-pt > /dev/null 2>&1 &
at_step $Q2; log "queue gates pt-s$N"
bash $E/scripts/launch_t32_gate.sh $CK $N ts-overlap-t34-pt-s$N pt-s$N "t31gates ar pt d27" task34-stage3-pt > /dev/null 2>&1
wait; log done
