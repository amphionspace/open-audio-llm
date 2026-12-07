#!/usr/bin/env bash
# tasks/32: the final gate of one stage-2 arm (README "完成条件"). Queues its 1-node ACP jobs right away (PARTS, default
# "t31gates ar": the task 31 gates, job_t31_gate.sh | the Arabic suites and ctx-v2, job_t32_gate_ar.sh | d27: G3's 27
# delivery suites, job_t32_d27.sh), so they take the arm's nodes as its training ends, and puts CKPT_ROOT/checkpoint-STEP
# in the ae cache as NAME once export() has renamed it into place; the jobs wait for NAME. Caching as in
# t32_early_check.sh (regular files only: eval_lanes serves without MTP).
# usage (dev machine, background): launch_t32_gate.sh CKPT_ROOT STEP NAME TAG [PARTS [SUB]]   (logs: SUB/gate-TAG-*/logs,
# this script's own lines in SUB/gate-TAG-launch.log; SUB default task32-stage2)
# tasks/34 adds the part pt (job_t34_gate_pt.sh, the Portuguese suites) and SUB task34-stage3-pt.
set -u; umask 002
R=$1; S=$2; NAME=$3; T=$4; PARTS=${5:-t31gates ar}; SUB=${6:-task32-stage2}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
L=/workspace/data/ts-overlap-20261119/$SUB/gate-$T-launch.log
log() { echo "$1 $(date -u +%FT%TZ)" >> $L; }
declare -A JOB=([t31gates]=job_t31_gate.sh [ar]=job_t32_gate_ar.sh [d27]=job_t32_d27.sh [pt]=job_t34_gate_pt.sh)
for p in $PARTS; do bash $E/scripts/job_t31_gate_submit.sh $NAME $T-$p ${JOB[$p]} $SUB >> $L 2>&1 & sleep 20; done
# a second call for the arm's other PARTS finds NAME already cached and does not stage a second copy
if ! bash $AEM fetch $NAME > /dev/null 2>&1; then
  C=$R/checkpoint-$S; log "waiting for $C"
  until [ -f $C/model.safetensors ]; do sleep 60; done
  OUT=$(bash $AEM stage 2>/dev/null | tail -1); [ -d "$OUT" ] || { log "no stage dir"; exit 2; }
  for f in $C/*; do [ -f "$f" ] && [ ! -L "$f" ] && cp -p "$f" $OUT/; done
  cmp $C/model.safetensors $OUT/model.safetensors || { log "copy differs"; exit 2; }
  bash $AEM put --name $NAME $OUT 2>&1 | grep -v -i "secret\|access_key" | tail -2 >> $L
fi
bash $AEM fetch $NAME > /dev/null 2>&1 && log "cached $NAME" || log "fetch $NAME failed"
wait; log done
