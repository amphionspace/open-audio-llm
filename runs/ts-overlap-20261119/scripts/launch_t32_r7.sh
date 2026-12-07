#!/usr/bin/env bash
# tasks/32 seventh round, the Arabic delivery round (README "第七轮"): launch configs/train-t32-stage2-noctx-r7.yaml on one
# ACP node and queue its final gate, as launch_t34r2_pt.sh does. No early check: from 12-04 16Z the other nodes are in
# the new-language cleaning window, so a second job would only start once training is over; the change is data-only
# against round 6, whose run passed every other gate.
# 1. submit; admit its pods on the W&B forwarder (job_t32_admit.sh);
# 2. at step 18,532 queue the final gate of checkpoint-19332: task 31 gates (incl. asrfull for the non-speech gate),
#    Arabic suites, the 27 delivery suites (incl. hotword-bench for the hotword-mode non-speech gate).
# usage (dev machine, background): launch_t32_r7.sh   (log: task32-stage2/launch-r7.log)
set -u; umask 002
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; K=/workspace/data/ts-overlap-20261119/task32-stage2
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
CFG=train-t32-stage2-noctx-r7.yaml; CK=$K/checkpoints-noctx-r7; N=19332; Q=18532
log() { echo "$1 $(date -u +%FT%TZ)"; }
cd /workspace/workspace/mingdong/repo/oal-clean-teacher
PYTHONPATH=$E/shared/code-v7/src timeout 400 $PY -m open_audio_llm.cli train --config $E/configs/$CFG 2>&1 \
  | grep -v -i "secret\|access_key" | tail -2
A=$(ls -d $E/tasks/32-stage2-llm-arabic/attempts-noctx/[0-9]* | tail -1)
grep -q '"execution": "submitted"' $A/status.json || { log "not submitted ($A)"; exit 1; }
grep -q "configs/$CFG" $A/status.json || { log "latest attempt $A is not $CFG"; exit 1; }
log "submitted $A"
# W&B admission in the background: the training never waits on W&B (it backfills), nor does queueing its gate
bash $E/scripts/job_t32_admit.sh $A > /dev/null 2>&1 &
until [ "$(grep -oE '^step [0-9]+/' $A/logs/process.log 2>/dev/null | tail -1 | grep -oE '[0-9]+')" -ge $Q ] 2>/dev/null; do sleep 120; done
log "queue gates noctxr7-s$N"
bash $E/scripts/launch_t32_gate.sh $CK $N ts-overlap-t32-noctxr7-s$N noctxr7-s$N "t31gates ar d27" task32-stage2 > /dev/null 2>&1
log done
