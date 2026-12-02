#!/usr/bin/env bash
# tasks/33: serve each cached model in turn on one dev-machine GPU (shared/pack-mtp-cap, ASR route, no MTP, as
# fourhz_probe.sh) and run first_char_eval.py on zh_first_char_quiet@eval-v1-20261201; then log every summary to one
# W&B run (log_summary_wandb.py, job_type first-char-eval).
# usage (dev machine, background): first_char_eval.sh GPU PORT OUT_DIR WANDB_NAME NAME=CACHE_NAME ...   (FCQ_VERSION=eval-v2-20261201 for v2)
set -u
GPU=$1; PORT=$2; O=$3; WB=$4; shift 4; mkdir -p $O
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
PY=/workspace/workspace/mingdong/miniconda3/envs/vllm-serving/bin/python
AEPY=/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv/bin/python
export AE_SRC=/workspace/data/ts-overlap-20261119/ar-baseline/amphion-eval-0.15.0-ca7d87f
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for spec in "$@"; do n=${spec%%=*}; c=${spec#*=}
  M=$(bash /workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh fetch $c) || { echo "fetch $c failed"; continue; }
  CUDA_VISIBLE_DEVICES=$GPU MODEL=$M PYTHON=$PY PORT=$PORT NAME=fce-$n GPU_UTIL=0.5 AMPHION_MTP_TOKENS=0 \
    setsid bash $E/shared/pack-mtp-cap/serve.sh asr --max-num-seqs 48 > $O/serve-$n.log 2>&1 & a=$!
  until curl -s -m 5 http://127.0.0.1:$PORT/v1/models > /dev/null; do kill -0 $a 2>/dev/null || { echo "$n server died"; break; }; sleep 15; done
  if kill -0 $a 2>/dev/null; then
    echo "$n ready $(date -u +%FT%TZ)"
    $AEPY -I $E/scripts/first_char_eval.py http://127.0.0.1:$PORT fce-$n $n $O; echo "$n rc=$? $(date -u +%FT%TZ)"
  fi
  kill -TERM -$a; wait $a 2>/dev/null; while pgrep -g $a > /dev/null; do sleep 5; done
done
# W&B: key from ~/.bashrc's wandb_token, through the dev machine's local proxy (memory: wandb-local-proxy)
WANDB_API_KEY=$(grep '^export wandb_token=' ~/.bashrc | sed -E 's/^export wandb_token=//; s/^"//; s/"$//') \
HTTPS_PROXY=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 no_proxy= NO_PROXY= \
  /workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python -I $E/scripts/log_summary_wandb.py $WB first-char-eval $O/*-summary.json
echo "done $(date -u +%FT%TZ)"
