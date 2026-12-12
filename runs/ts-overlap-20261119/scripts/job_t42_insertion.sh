#!/bin/bash
# tasks/42 white-box: owner_insertion.py (Tdtech owner recording, other-speaker vs own-line margins) for each model, one
# queue per GPU (models dealt round-robin). Dev machine: GPUS="2 4" (HF bf16 forward, well under 20 GB per card).
# Inputs: 12.05's badcase v4 run (same samples for all); --own-run (served-output check) only for e31l0 and r1205.
# usage: [GPUS="g ..."] job_t42_insertion.sh T1=DIR1 T2=DIR2 ...   (out: D/task42-rootcause/insertion/T.jsonl, logs T.log)
set -u; umask 000
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
O=$D/task42-rootcause/insertion; mkdir -p $O
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python; C7=$E/shared/code-v7; A=/workspace/data/ae-runs
REF=$A/ts-overlap-t32-noctxr7-s19332/runs/run-20261210T150316Z-ae01f60a
declare -A OWN=([r1205]=$REF [e31l0]=$A/ts-overlap-t31-dialog-s30000/runs/run-20261212T042052Z-e3aae7a7)
export PYTHONPATH=$C7/src:$C7/audio-data-contract-src:$E/scripts AUDIO_DATA_ROOTS_FILE=/workspace/data/registry/roots.json HF_HUB_OFFLINE=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=(${GPUS:-0 1 2 3 4 5 6 7})
for q in ${!G[@]}; do
  ( i=0; for x in "$@"; do
      if [ $((i % ${#G[@]})) = $q ]; then T=${x%%=*}
        CUDA_VISIBLE_DEVICES=${G[$q]} $PY $E/scripts/owner_insertion.py --checkpoint ${x#*=} --run-dir $REF --own-run "${OWN[$T]:-}" \
          --out $O/$T.jsonl > $O/$T.log 2>&1; echo "$T rc=$? $(date -u +%FT%TZ)" >> $O/status.txt
      fi; i=$((i + 1)); done ) &
done
wait; echo "done $(date -u +%FT%TZ)" >> $O/status.txt
