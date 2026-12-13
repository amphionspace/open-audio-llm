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
# 显存预算同 job_t42_probe.sh：有预算的主机上必须在 open-audio-llm gpu-guard run 下跑，每个模型前等上一个放完显存。
OAL_PY="env PYTHONPATH=${OAL_SRC:-/workspace/workspace/mingdong/repo/open-audio-llm/src} /workspace/workspace/mingdong/repo/open-audio-llm/.venv/bin/python"
env -u PYTHONPATH $OAL_PY -c "import sys; from open_audio_llm.gpu_guard import policy; sys.exit(10 if policy() else 11)"; budget=$?
if [ $budget != 11 ]; then
  [ -n "${OPEN_AUDIO_LLM_GPU_GUARD_ROOT:-}" ] || { echo "GPU-budgeted host (or no gpu_guard: $budget): run under open-audio-llm gpu-guard run" >&2; exit 4; }
  WAIT_FREE=1
fi
G=(${GPUS:-0 1 2 3 4 5 6 7})
for q in ${!G[@]}; do
  ( i=0; for x in "$@"; do
      if [ $((i % ${#G[@]})) = $q ]; then T=${x%%=*}
        [ -n "${WAIT_FREE:-}" ] && env -u PYTHONPATH $OAL_PY -m open_audio_llm.cli gpu-guard wait-free --gpus ${G[$q]} --timeout 300 >> $O/$T.log 2>&1
        CUDA_VISIBLE_DEVICES=${G[$q]} $PY $E/scripts/owner_insertion.py --checkpoint ${x#*=} --run-dir $REF --own-run "${OWN[$T]:-}" \
          --catalog $D/delivery-v3-catalog --out $O/$T.jsonl >> $O/$T.log 2>&1; echo "$T rc=$? $(date -u +%FT%TZ)" >> $O/status.txt
      fi; i=$((i + 1)); done ) &
done
wait; echo "done $(date -u +%FT%TZ)" >> $O/status.txt
