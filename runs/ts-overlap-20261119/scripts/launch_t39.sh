#!/usr/bin/env bash
# tasks/39 (README "配方", copy of launch_t37.sh): launch one arm's configs/train-t39-<arm>.yaml on one ACP node and queue its final gate, as
# launch_t37.sh does. No early check. Gate parts = launch_t37.sh: task 31 gates, Arabic, Portuguese, the 27 delivery suites.
# 1. submit; admit its pods on the W&B forwarder in the background (training never waits on W&B);
# 2. 800 steps before the end, queue the final gate of the last checkpoint:
#    fix: task 31 gates (incl. asrfull for the blank-stratum gate), Arabic suites, the 27 delivery suites;
#    pt:  the same plus the Portuguese suites.
# usage (dev machine, background): launch_t39.sh arpt|arptzh|ptzh|num30|num50|n3kseed   (log: task39-hotword-confusables/launch-<arm>.log)
set -u; umask 002
ARM=$1; SMOKE=${2:-}
E=/workspace/workspace/mingdong/repo/oal-hotword-conf/runs/ts-overlap-20261119; G=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; K=/workspace/data/ts-overlap-20261119/task39-hotword-confusables
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
case $ARM in arpt|arptzh|ptzh|num30|num50|n3kseed) PARTS="t31gates ar pt d27" ;; *) echo "arm arpt|arptzh|ptzh|num30|num50|n3kseed"; exit 2 ;; esac
if [ "$SMOKE" = smoke ]; then CFG=smoke-acp-train-t39-$ARM.yaml; AD=attempts-smoke-acp-$ARM; else CFG=train-t39-$ARM.yaml; AD=attempts-$ARM; fi
N=$(grep -oE '^  steps: [0-9]+' $E/configs/$CFG | grep -oE '[0-9]+'); Q=$((N - 800)); CK=$K/$ARM/checkpoints
log() { echo "$1 $(date -u +%FT%TZ)"; }
cd /workspace/workspace/mingdong/repo/oal-hotword-conf
PYTHONPATH=$E/shared/code-v7/src timeout 400 $PY -m open_audio_llm.cli train --config $E/configs/$CFG 2>&1 \
  | grep -v -i "secret\|access_key" | tail -2
A=$(ls -d $E/tasks/39-hotword-confusables/$AD/[0-9]* | tail -1)
grep -q '"execution": "submitted"' $A/status.json || { log "not submitted ($A)"; exit 1; }
grep -q "configs/$CFG" $A/status.json || { log "latest attempt $A is not $CFG"; exit 1; }
log "submitted $A"
bash $G/scripts/job_t32_admit.sh $A > /dev/null 2>&1 &
[ "$SMOKE" = smoke ] && { log "smoke: no gate"; exit 0; }
until [ "$(grep -oE '^step [0-9]+/' $A/logs/process.log 2>/dev/null | tail -1 | grep -oE '[0-9]+')" -ge $Q ] 2>/dev/null; do sleep 120; done
log "queue gates t39$ARM-s$N"
bash $G/scripts/launch_t32_gate.sh $CK $N ts-overlap-t39-$ARM-s$N t39$ARM-s$N "$PARTS" task39-hotword-confusables > /dev/null 2>&1
log done
