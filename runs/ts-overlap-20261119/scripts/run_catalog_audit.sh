#!/bin/bash
# Render a listening audit of a trainer-owned catalog data config with the trainer's data code (code-v7) and main's
# open_audio_llm/data_streams.py (loaded by path: the two open_audio_llm packages cannot share a process).
# usage: run_catalog_audit.sh DATA_CONFIG OUT_DIR [N=40] [SEED=0]
set -eu
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; C7=$E/shared/code-v7
MAIN=${OAL_SRC:-/workspace/workspace/mingdong/repo/open-audio-llm/src}
export AUDIT_DATA_CONFIG=$1 PYTHONPATH=$C7/src:$C7/audio-data-contract-src AUDIO_DATA_ROOTS_FILE=/workspace/data/registry/roots.json HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES= /workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python - "$1" "$2" "${3:-40}" "${4:-0}" "$MAIN" "$E/scripts/catalog_audit_samples.py" <<'PY'
import importlib.util, sys
config, out, n, seed, main, gen = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
spec = importlib.util.spec_from_file_location("data_streams_main", f"{main}/open_audio_llm/data_streams.py")
ds = importlib.util.module_from_spec(spec); spec.loader.exec_module(ds)
print(ds.render_audit(f"{gen}:samples", [config], n, seed, out))
PY
