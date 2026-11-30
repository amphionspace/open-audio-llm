#!/usr/bin/env bash
# tasks/32 third round (11-30, user: train first): one arm of stage 2 with allspk-asr under CE
# (configs/train-t32-stage2{,-noctx}-allspk.yaml, 1 node each), on a free ACP node. Same steps as launch_t32_lid.sh, except:
# no holder jobs to stop, and the 0.25 early check runs on ACP (the dev GPUs are taken by another user) as the task 31
# gates of checkpoint-2830 (launch_t32_gate.sh PARTS t31gates: scene-asr drops, Chinese / English plain ASR and tags, v12,
# TS, meetings, Spanish); it is queued at step 2,000 (~28 min before, 2 s/step), the final gate at step 10,400.
# 1. wait for the allspk CE preflight (job_t32_preflight.sh allspk) of this arm to pass;
# 2. submit; admit its pods on the W&B forwarder (job_t32_admit.sh);
# 3. queue the early check, then the final gate (task 31 gates, Arabic + ctx-v2, G3's 27 suites).
# usage (dev machine, background): launch_t32_allspk.sh s2|noctx   (log: task32-stage2/launch-allspk-ARM.log)
set -u; umask 002
ARM=$1
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; K=/workspace/data/ts-overlap-20261119/task32-stage2
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
case $ARM in
  s2) CFG=train-t32-stage2-allspk.yaml; PF=t32-ce-allspk; AD=attempts; CK=checkpoints-allspk; T=s2allspk ;;
  noctx) CFG=train-t32-stage2-noctx-allspk.yaml; PF=t32-ce-noctx-allspk; AD=attempts-noctx; CK=checkpoints-noctx-allspk; T=noctxallspk ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
log() { echo "$1 $(date -u +%FT%TZ)"; }
until grep -q "^$PF rc=" $K/preflight/status.txt 2>/dev/null; do sleep 60; done
grep -q "^$PF rc=0" $K/preflight/status.txt || { log "$PF preflight failed"; exit 2; }
log "preflight $PF passed"
cd /workspace/workspace/mingdong/repo/oal-clean-teacher
PYTHONPATH=$E/shared/code-v5/src timeout 400 $PY -m open_audio_llm.cli train --config $E/configs/$CFG 2>&1 \
  | grep -v -i "secret\|access_key" | tail -2
A=$(ls -d $E/tasks/32-stage2-llm-arabic/$AD/[0-9]* | tail -1)
grep -q '"execution": "submitted"' $A/status.json || { log "not submitted ($A)"; exit 1; }
log "submitted $A"
bash $E/scripts/job_t32_admit.sh $A; log "admitted $A"
at_step() {  # wait until the training log reaches step $1
  until [ "$(grep -oE '^step [0-9]+/' $A/logs/process.log 2>/dev/null | tail -1 | grep -oE '[0-9]+')" -ge $1 ] 2>/dev/null; do sleep 120; done; }
at_step 2000; log "queue early check $T-ck2830"
bash $E/scripts/launch_t32_gate.sh $K/$CK 2830 ts-overlap-t32-$T-ck2830 $T-ck2830 "t31gates" > /dev/null 2>&1 &
at_step 10400; log "queue gates $T-s11319"
bash $E/scripts/launch_t32_gate.sh $K/$CK 11319 ts-overlap-t32-$T-s11319 $T-s11319 "t31gates ar d27" > /dev/null 2>&1
wait; log done
