#!/usr/bin/env bash
# tasks/32 third round (11-30, user: train first): one arm of stage 2 with allspk-asr under CE
# (configs/train-t32-stage2{,-noctx}-allspk.yaml, 1 node each), on a free ACP node. Same steps as launch_t32_lid.sh, except:
# no holder jobs to stop, and the 0.25 early check runs on ACP (the dev GPUs are taken by another user) as the task 31
# gates of checkpoint-2830 (launch_t32_gate.sh PARTS t31gates: scene-asr drops, Chinese / English plain ASR and tags, v12,
# TS, meetings, Spanish); it is queued at step 2,000 (~28 min before, 2 s/step), the final gate at step 10,400.
# 1. wait for the allspk CE preflight (job_t32_preflight.sh allspk) of this arm to pass;
# 2. submit; admit its pods on the W&B forwarder (job_t32_admit.sh);
# 3. queue the early check, then the final gate (task 31 gates, Arabic + ctx-v2, G3's 27 suites).
# Fourth round (12-01, + 11.17's plain-ASR block under CE, configs/train-t32-stage2{,-noctx}-asrce.yaml): arms s2asrce /
# noctxasrce, 14,149 steps, early check at checkpoint-3537 (queued at step 2,707), final gate queued at step 13,229.
# Fifth round (README "第五轮": dialogue CE stream, Arabic transcription x2, wenetspeech_clean final v6,
# configs/train-t32-stage2{,-noctx}-r5.yaml): arms s2r5 / noctxr5, 18,545 steps; the replay preflight must pass too;
# early check at checkpoint-4636 (task 31 gates + Arabic, queued at step 3,936), final gate queued at step 17,745.
# Sixth round (README "第六轮": English plain-ASR rows x2, replay KL teacher corrected to the spec's spacing / digit rules,
# configs/train-t32-stage2{,-noctx}-r6.yaml): arms s2r6 / noctxr6, 18,947 steps; the replay preflight is round 5's;
# early check at checkpoint-4737 (task 31 gates + Arabic, queued at step 4,037), final gate queued at step 18,147.
# usage (dev machine, background): launch_t32_allspk.sh s2|noctx|s2asrce|noctxasrce|s2r5|noctxr5|s2r6|noctxr6   (log: task32-stage2/launch-ARM.log)
set -u; umask 002
ARM=$1
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; K=/workspace/data/ts-overlap-20261119/task32-stage2
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
case $ARM in
  s2) CFG=train-t32-stage2-allspk.yaml; PF=t32-ce-allspk; AD=attempts; CK=checkpoints-allspk; T=s2allspk; N=11319; C1=2830; Q1=2000; Q2=10400 ;;
  noctx) CFG=train-t32-stage2-noctx-allspk.yaml; PF=t32-ce-noctx-allspk; AD=attempts-noctx; CK=checkpoints-noctx-allspk; T=noctxallspk; N=11319; C1=2830; Q1=2000; Q2=10400 ;;
  s2asrce) CFG=train-t32-stage2-asrce.yaml; PF=t32-ce-asrce; AD=attempts; CK=checkpoints-asrce; T=s2asrce; N=14149; C1=3537; Q1=2707; Q2=13229 ;;
  noctxasrce) CFG=train-t32-stage2-noctx-asrce.yaml; PF=t32-ce-noctx-asrce; AD=attempts-noctx; CK=checkpoints-noctx-asrce; T=noctxasrce; N=14149; C1=3537; Q1=2707; Q2=13229 ;;
  s2r5) CFG=train-t32-stage2-r5.yaml; PF=t32-ce-r5; PR=t32-replay-r5; AD=attempts; CK=checkpoints-r5; T=s2r5; N=18545; C1=4636; Q1=3936; Q2=17745; P1="t31gates ar" ;;
  noctxr5) CFG=train-t32-stage2-noctx-r5.yaml; PF=t32-ce-noctx-r5; PR=t32-replay-r5; AD=attempts-noctx; CK=checkpoints-noctx-r5; T=noctxr5; N=18545; C1=4636; Q1=3936; Q2=17745; P1="t31gates ar" ;;
  s2r6) CFG=train-t32-stage2-r6.yaml; PF=t32-ce-r6; PR=t32-replay-r5; AD=attempts; CK=checkpoints-r6; T=s2r6; N=18947; C1=4737; Q1=4037; Q2=18147; P1="t31gates ar" ;;
  noctxr6) CFG=train-t32-stage2-noctx-r6.yaml; PF=t32-ce-noctx-r6; PR=t32-replay-r5; AD=attempts-noctx; CK=checkpoints-noctx-r6; T=noctxr6; N=18947; C1=4737; Q1=4037; Q2=18147; P1="t31gates ar" ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
log() { echo "$1 $(date -u +%FT%TZ)"; }
until grep -q "^$PF rc=" $K/preflight/status.txt 2>/dev/null; do sleep 60; done
grep -q "^$PF rc=0" $K/preflight/status.txt || { log "$PF preflight failed"; exit 2; }
if [ -n "${PR:-}" ]; then
  until grep -q "^$PR rc=" $K/preflight/status.txt 2>/dev/null; do sleep 60; done
  grep -q "^$PR rc=0" $K/preflight/status.txt || { log "$PR preflight failed"; exit 2; }
fi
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
at_step $Q1; log "queue early check $T-ck$C1"
bash $E/scripts/launch_t32_gate.sh $K/$CK $C1 ts-overlap-t32-$T-ck$C1 $T-ck$C1 "${P1:-t31gates}" > /dev/null 2>&1 &
at_step $Q2; log "queue gates $T-s$N"
bash $E/scripts/launch_t32_gate.sh $K/$CK $N ts-overlap-t32-$T-s$N $T-s$N "t31gates ar d27" > /dev/null 2>&1
wait; log done
