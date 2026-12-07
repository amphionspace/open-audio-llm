#!/usr/bin/env bash
# tasks/32 second round (11-30, user: retrain with the fixed data, same recipe): S2 and S2-noctx on the CE streams with
# yodas_ar / masc @ar-train-lid-20261130 (configs/train-t32-stage2{,-noctx}-lid.yaml), on the nodes held by the
# nodehold holder jobs (acp_holder.py). Same steps as launch_t32_after_t31.sh 4-6, then the final gates:
# 1. wait for the lid CE preflight (job_t32_preflight.sh lid) to pass;
# 2. submit S2 (2 nodes); once queued stop two holders; admit its pods; start its 0.25 early check (dev GPU pairs 0/2/4);
# 3. submit S2-noctx (1 node); once queued stop one holder; admit; start its early check (pairs 2/4/4);
# 4. about half an hour before each training ends (step >= 9,300), queue its final gate (launch_t32_gate.sh: task 31
#    gates, Arabic + ctx-v2, G3's 27 suites); the jobs take the nodes as the trainings end.
# usage (dev machine, background): launch_t32_lid.sh
set -u; umask 002
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119; K=$D/task32-stage2
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
SCO=/workspace/workspace/mingdong/.claude/tmp/claude-1001/-workspace-workspace-mingdong-repo-open-audio-llm/318bdda7-689c-4e40-984e-5390ca3a2d12/scratchpad/sco.sh
log() { echo "$1 $(date -u +%FT%TZ)"; }
until grep -q "^t32-ce-noctx-lid rc=" $K/preflight/status.txt 2>/dev/null; do sleep 60; done
grep -q "^t32-ce-lid rc=0" $K/preflight/status.txt && grep -q "^t32-ce-noctx-lid rc=0" $K/preflight/status.txt \
  || { log "lid preflight failed"; exit 2; }
log "preflight passed"
holders() {  # running holder jobs of this round, oldest first
  timeout 90 bash $SCO acp jobs list --workspace-name=workspace-whai 2>/dev/null | grep -v -i "secret\|access_key" \
    | awk -F'|' '$4 ~ /retrain-nodehold/ && $9 ~ /RUNNING/ {gsub(/ /, "", $2); print $2}' | tac; }
submit() {  # CONFIG ATTEMPTS_DIR N_HOLDERS: launcher submit, stop N holders once queued, then admit the pods (blocks)
  cd /workspace/workspace/mingdong/repo/oal-clean-teacher
  PYTHONPATH=$E/shared/code-v5/src timeout 400 $PY -m open_audio_llm.cli train --config $1 2>&1 \
    | grep -v -i "secret\|access_key" | tail -2
  local a=$(ls -d $2/[0-9]* | tail -1)
  grep -q '"execution": "submitted"' $a/status.json || { log "not submitted ($a)"; return 1; }
  log "submitted $a"
  for h in $(holders | head -$3); do
    timeout 120 bash $SCO acp jobs stop --workspace-name=workspace-whai $h 2>&1 | grep -v -i "secret\|access_key" | tail -1
    log "stopped holder $h"; done
  bash $E/scripts/job_t32_admit.sh $a; log "admitted $a"; }
submit $E/configs/train-t32-stage2-lid.yaml $E/tasks/32-stage2-llm-arabic/attempts 2 || exit 1
bash $E/scripts/t32_early_check.sh $K/checkpoints-lid 2572 ts-overlap-t32-s2lid-ck2572 t32s2lid-ck2572 0 2 4 > $K/early-s2lid.log 2>&1 &
submit $E/configs/train-t32-stage2-noctx-lid.yaml $E/tasks/32-stage2-llm-arabic/attempts-noctx 1 \
  && bash $E/scripts/t32_early_check.sh $K/checkpoints-noctx-lid 2572 ts-overlap-t32-noctxlid-ck2572 t32noctxlid-ck2572 2 4 4 \
     > $K/early-noctxlid.log 2>&1 &
# Gates are queued about half an hour before each training ends: a queued gate job takes any node that frees and waits
# at most 90 min for its model, so queued at the start it could time out on another job's freed node.
# The attempt dir is named, not taken as the newest: the S2-noctx submit runs in the background, and on 11-30 05:38 the
# newest dir was still attempts-noctx/001 (finished), so its gates were queued at once (stopped at 05:52).
gate() {  # ATTEMPT_DIR CKPT_ROOT NAME TAG
  local a=$1
  until [ "$(grep -oE '^step [0-9]+/' $a/logs/process.log 2>/dev/null | tail -1 | grep -oE '[0-9]+')" -ge 9300 ] 2>/dev/null; do sleep 120; done
  log "queue gates $4"
  bash $E/scripts/launch_t32_gate.sh $2 10290 $3 $4 "t31gates ar d27" > /dev/null 2>&1; }
gate $E/tasks/32-stage2-llm-arabic/attempts/002 $K/checkpoints-lid ts-overlap-t32-s2lid-s10290 s2lid-s10290 &
gate $E/tasks/32-stage2-llm-arabic/attempts-noctx/002 $K/checkpoints-noctx-lid ts-overlap-t32-noctxlid-s10290 noctxlid-s10290 &
wait; log done
