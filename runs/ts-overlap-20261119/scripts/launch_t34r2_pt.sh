#!/usr/bin/env bash
# tasks/34 round 2 (README "第二轮"): launch configs/train-t34r2-stage3-pt.yaml on one ACP node and queue its gates, as
# launch_t34_pt.sh does for round 1, minus its wait for the separate preflight jobs: the ACP smoke of the same data
# (smoke-acp-train-t34r2-pt.yaml) passed and the node runs the data preflight again before training.
# 1. submit; admit its pods on the W&B forwarder (job_t32_admit.sh);
# 2. at step 4,061 queue the early check of checkpoint-4761 (task 31 gates, Arabic, Portuguese; README "第二轮"),
#    at step 18,245 the final gate of checkpoint-19045 (+ the 27 delivery suites for the comparison with the start point).
# usage (dev machine, background): launch_t34r2_pt.sh   (log: task34-stage3-pt/launch-r2.log)
set -u; umask 002
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; K=/workspace/data/ts-overlap-20261119/task34-stage3-pt
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
CFG=train-t34r2-stage3-pt.yaml; CK=$K/checkpoints-r2; N=19045; C1=4761; Q1=4061; Q2=18245
log() { echo "$1 $(date -u +%FT%TZ)"; }
cd /workspace/workspace/mingdong/repo/oal-clean-teacher
PYTHONPATH=$E/shared/code-v5/src timeout 400 $PY -m open_audio_llm.cli train --config $E/configs/$CFG 2>&1 \
  | grep -v -i "secret\|access_key" | tail -2
A=$(ls -d $E/tasks/34-stage3-llm-portuguese/attempts-r2/[0-9]* | tail -1)
grep -q '"execution": "submitted"' $A/status.json || { log "not submitted ($A)"; exit 1; }
log "submitted $A"
bash $E/scripts/job_t32_admit.sh $A; log "admitted $A"
at_step() {  # wait until the training log reaches step $1
  until [ "$(grep -oE '^step [0-9]+/' $A/logs/process.log 2>/dev/null | tail -1 | grep -oE '[0-9]+')" -ge $1 ] 2>/dev/null; do sleep 120; done; }
at_step $Q1; log "queue early check pt2-ck$C1"
bash $E/scripts/launch_t32_gate.sh $CK $C1 ts-overlap-t34r2-pt-ck$C1 pt2-ck$C1 "t31gates ar pt" task34-stage3-pt > /dev/null 2>&1 &
at_step $Q2; log "queue gates pt2-s$N"
bash $E/scripts/launch_t32_gate.sh $CK $N ts-overlap-t34r2-pt-s$N pt2-s$N "t31gates ar pt d27" task34-stage3-pt > /dev/null 2>&1
wait; log done
