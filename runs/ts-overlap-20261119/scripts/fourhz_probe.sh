#!/usr/bin/env bash
# Serve each cached model in turn on one dev-machine GPU (shared/pack-mtp-cap, ASR route only, no MTP, as eval_lanes.sh)
# and run fourhz_probe.py on the downstream's five WAVs.
# usage (dev machine, background): [WAVS=DIR] fourhz_probe.sh GPU PORT OUT_DIR NAME=CACHE_NAME ...   (WAVS: the 0*.wav files sent, default the downstream samples)
set -u
GPU=$1; PORT=$2; O=$3; shift 3; mkdir -p $O
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
PY=/workspace/workspace/mingdong/miniconda3/envs/vllm-serving/bin/python
W=${WAVS:-/workspace/data/ts-overlap-20261119/badcase-fourhz-20261130/src/samples}
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for spec in "$@"; do n=${spec%%=*}; c=${spec#*=}
  M=$(bash /workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh fetch $c) || { echo "fetch $c failed"; continue; }
  CUDA_VISIBLE_DEVICES=$GPU MODEL=$M PYTHON=$PY PORT=$PORT NAME=fourhz-$n GPU_UTIL=0.4 AMPHION_MTP_TOKENS=0 \
    setsid bash $E/shared/pack-mtp-cap/serve.sh asr --max-num-seqs 8 > $O/serve-$n.log 2>&1 & a=$!
  until curl -s -m 5 http://127.0.0.1:$PORT/v1/models > /dev/null; do kill -0 $a 2>/dev/null || { echo "$n server died"; break; }; sleep 15; done
  kill -0 $a 2>/dev/null && { echo "$n ready $(date -u +%FT%TZ)"; $PY -I $E/scripts/fourhz_probe.py http://127.0.0.1:$PORT fourhz-$n $n $O/probe.jsonl $W/0*.wav; }
  kill -TERM -$a; wait $a 2>/dev/null; while pgrep -g $a > /dev/null; do sleep 5; done
done
echo "done $(date -u +%FT%TZ)"
