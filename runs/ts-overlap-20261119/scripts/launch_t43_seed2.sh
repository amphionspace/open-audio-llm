#!/usr/bin/env bash
# Seed-swap control (founder 12-15): same recipe as launch_t43.sh, training seed 20261216, own attempts and checkpoints.
# tasks/43 (from launch_t42.sh): launch configs/train-t43-a07-nodlg.yaml on one ACP node through the CURRENT open-audio-llm
# launcher (shared main: evidence and data stream gates, #190/#322/#347; adc with provenance_of), not code-v8's:
# 1. submit; admit its pods on the W&B forwarder in the background (training never waits on W&B);
# 2. first checkpoint (25%): Tdtech badcase v4 incl. owner mode on a 4-GPU ACP node (job_t42_lineage_submit.sh, MODEL_DIR);
# 3. 800 steps before the end, submit the delivery gate v3 (job_dv3_submit.sh) and cache the last checkpoint as
#    ts-overlap-t43-a07-nodlg-s<steps>.
# The gate runs on vLLM 0.18 (PACK=shared/pack-mtp-cap) like the 11.17 / 12.05 gate v3 results it is compared with
# (job_delivery_v3.sh defaults to the vLLM 0.32 package since 4d6bfbdd).
# usage (dev machine, background, through task37-round9/plainenv.sh): launch_t43.sh   (log: task43-stage2-a07/launch.log)
set -u; umask 002
ARM=a07-nodlg-seed2
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; K=/workspace/data/ts-overlap-20261119/task43-stage2-a07
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
CFG=train-t43-$ARM.yaml; AD=attempts-seed2
OAL=${OAL_SRC:-/workspace/workspace/mingdong/repo/open-audio-llm/src}; ADC=${ADC_SRC:-/workspace/workspace/mingdong/scratch/adc-462/src}
N=$(grep -oE '^  steps: [0-9]+' $E/configs/$CFG | grep -oE '[0-9]+'); Q=$((N - 800)); CK=$K/checkpoints-seed2
NAME=ts-overlap-t43-$ARM-s$N
log() { echo "$1 $(date -u +%FT%TZ)"; }
cd /workspace/workspace/mingdong/repo/oal-clean-teacher
PYTHONPATH=$OAL:$ADC timeout 400 /workspace/workspace/mingdong/repo/open-audio-llm/.venv/bin/python -m open_audio_llm.cli train --config $E/configs/$CFG 2>&1 \
  | grep -v -i "secret\|access_key" | tail -2
A=$(ls -d $E/tasks/43-stage2-a07-nodlg/$AD/[0-9]* | tail -1)
grep -q '"execution": "submitted"' $A/status.json || { log "not submitted ($A)"; exit 1; }
grep -q "configs/$CFG" $A/status.json || { log "latest attempt $A is not $CFG"; exit 1; }
log "submitted $A"
bash $E/scripts/job_t32_admit.sh $A > /dev/null 2>&1 &
( until C1=$(ls -d $CK/checkpoint-* 2>/dev/null | sort -t- -k2 -n | head -1) && [ -f "$C1/model.safetensors" ]; do sleep 120; done
  sleep 60; log "first checkpoint $C1"
  SPEC=N3lS.Ii.I60.4 bash $E/scripts/job_t42_lineage_submit.sh t43s2-early t43s2-ck${C1##*-}=$C1 ) &
until [ "$(grep -oE '^step [0-9]+/' $A/logs/process.log 2>/dev/null | tail -1 | grep -oE '[0-9]+')" -ge $Q ] 2>/dev/null; do sleep 120; done
log "submit gate v3 t43$ARM-s$N"
PACK=$E/shared/pack-mtp-cap SERVE_PY=/workspace/workspace/mingdong/miniconda3/envs/vllm-serving/bin/python \
  bash $E/scripts/job_dv3_submit.sh $NAME t43$ARM-s$N task43-stage2-a07
C=$CK/checkpoint-$N
until [ -f $C/model.safetensors ]; do sleep 60; done
OUT=$(bash $AEM stage 2>/dev/null | tail -1); [ -d "$OUT" ] || { log "no stage dir"; exit 2; }
for f in $C/*; do [ -f "$f" ] && [ ! -L "$f" ] && cp -p "$f" $OUT/; done
cmp $C/model.safetensors $OUT/model.safetensors || { log "copy differs"; exit 2; }
bash $AEM put --name $NAME $OUT 2>&1 | grep -v -i "secret\|access_key" | tail -2
bash $AEM fetch $NAME > /dev/null 2>&1 && log "cached $NAME" || log "fetch $NAME failed"
wait; log done
