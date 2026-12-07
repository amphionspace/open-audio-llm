#!/usr/bin/env bash
# tasks/31: build the record indexes of the two stage-1 replay configs (final v4 versions are new to the metadata cache)
# and run the loader's data preflight, outside the trainer: index building uses a spawn pool, and spawned children
# re-run an unguarded training script's top level (each loads the model on the GPU: the first smoke OOMed this way).
# usage: job_t31_preflight.sh   (CPU only)
set -u
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
O=/workspace/data/ts-overlap-20261119/task31-stage1/preflight; mkdir -p $O
export PYTHONPATH=$E/shared/code-v4/src:$E/shared/code-v4/audio-data-contract-src AUDIO_DATA_ROOTS_FILE=/workspace/data/registry/roots.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
for c in encreplay asrreplay; do
  $PY -m open_audio_llm.data.catalog_cache --data_config $E/configs/train-data-$c-t31.yaml --workers 24 --level-samples 0 \
      --world-size 16 --preflight-report $O/data-preflight-$c.json > $O/preflight-$c.log 2>&1
  echo "$c rc=$? $(date -u +%FT%TZ)" >> $O/status.txt
done
