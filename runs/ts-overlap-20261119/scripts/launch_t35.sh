#!/usr/bin/env bash
# tasks/35 (README "两个臂"): launch one arm's configs/train-t35-<arm>.yaml on one ACP node and queue its final gate, as
# launch_t32_r7.sh does. No early check: the new-language data line has node priority until 12-08 (README "完成条件").
# 1. submit; admit its pods on the W&B forwarder in the background (training never waits on W&B);
# 2. 800 steps before the end, queue the final gate of the last checkpoint:
#    fix: task 31 gates (incl. asrfull for the blank-stratum gate), Arabic suites, the 27 delivery suites;
#    pt:  the same plus the Portuguese suites.
# usage (dev machine, background): launch_t35.sh fix|pt [smoke]   (log: task35-round8/launch-<arm>.log)
set -u; umask 002
ARM=$1; SMOKE=${2:-}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; K=/workspace/data/ts-overlap-20261119/task35-round8
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
case $ARM in fix) PARTS="t31gates ar d27" ;; pt) PARTS="t31gates ar pt d27" ;; *) echo "arm fix|pt"; exit 2 ;; esac
if [ "$SMOKE" = smoke ]; then CFG=smoke-acp-train-t35-$ARM.yaml; AD=attempts-smoke-acp-$ARM; else CFG=train-t35-$ARM.yaml; AD=attempts-$ARM; fi
N=$(grep -oE '^  steps: [0-9]+' $E/configs/$CFG | grep -oE '[0-9]+'); Q=$((N - 800)); CK=$K/$ARM/checkpoints
log() { echo "$1 $(date -u +%FT%TZ)"; }
cd /workspace/workspace/mingdong/repo/oal-clean-teacher
PYTHONPATH=$E/shared/code-v7/src timeout 400 $PY -m open_audio_llm.cli train --config $E/configs/$CFG 2>&1 \
  | grep -v -i "secret\|access_key" | tail -2
A=$(ls -d $E/tasks/35-round8-pt-events/$AD/[0-9]* | tail -1)
grep -q '"execution": "submitted"' $A/status.json || { log "not submitted ($A)"; exit 1; }
grep -q "configs/$CFG" $A/status.json || { log "latest attempt $A is not $CFG"; exit 1; }
log "submitted $A"
bash $E/scripts/job_t32_admit.sh $A > /dev/null 2>&1 &
[ "$SMOKE" = smoke ] && { log "smoke: no gate"; exit 0; }
until [ "$(grep -oE '^step [0-9]+/' $A/logs/process.log 2>/dev/null | tail -1 | grep -oE '[0-9]+')" -ge $Q ] 2>/dev/null; do sleep 120; done
log "queue gates t35$ARM-s$N"
bash $E/scripts/launch_t32_gate.sh $CK $N ts-overlap-t35-$ARM-s$N t35$ARM-s$N "$PARTS" task35-round8 > /dev/null 2>&1
log done
