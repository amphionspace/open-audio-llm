#!/usr/bin/env bash
# Serve one cached model on one dev-machine GPU (shared/pack-mtp-cap, ASR route, no MTP) and run ar_train_lid_probe.py.
# usage (dev machine, background): ar_train_lid_probe.sh GPU PORT CACHE_NAME N OUT_JSONL [SOURCES_JSON]
set -u
GPU=$1; PORT=$2; C=$3; N=$4; OUT=$5; SRC=${6:-}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
PY=/workspace/workspace/mingdong/miniconda3/envs/vllm-serving/bin/python
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$(bash /workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh fetch $C) || { echo "fetch $C failed"; exit 2; }
CUDA_VISIBLE_DEVICES=$GPU MODEL=$M PYTHON=$PY PORT=$PORT NAME=lid-$C GPU_UTIL=0.4 AMPHION_MTP_TOKENS=0 \
  setsid bash $E/shared/pack-mtp-cap/serve.sh asr --max-num-seqs 32 > ${OUT%.jsonl}.serve.log 2>&1 & a=$!
until curl -s -m 5 http://127.0.0.1:$PORT/v1/models > /dev/null; do kill -0 $a 2>/dev/null || { echo "server died"; exit 2; }; sleep 15; done
echo "ready $(date -u +%FT%TZ)"
/workspace/workspace/mingdong/miniconda3/envs/amphion-eval/bin/python -I $E/scripts/ar_train_lid_probe.py http://127.0.0.1:$PORT lid-$C $N $OUT $SRC
echo "probe rc=$? $(date -u +%FT%TZ)"
kill -TERM -$a; wait $a 2>/dev/null; while pgrep -g $a > /dev/null; do sleep 5; done; echo done
