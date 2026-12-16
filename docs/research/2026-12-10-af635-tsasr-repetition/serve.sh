#!/usr/bin/env bash
# usage: serve.sh GPU PORT MTP_TOKENS LOG  — 11.17 weights on the vLLM 0.32 runtime, TS mode, no output cap
set -euo pipefail
PKG=/workspace/data/packages/amphionasr-1.7b-v3-ar-r7-confgate-vllm032
export CUDA_VISIBLE_DEVICES=$1 PORT=$2 AMPHION_MTP_TOKENS=$3
export MODEL=${MODEL:-/workspace/data/packages/amphionasr-1.7b-v3-v18aes-mtp-candidate/model}
export PYTHON=/workspace/workspace/mingdong/miniconda3/envs/vllm-serving-032/bin/python
export AMPHION_OUTPUT_CAP=0 GPU_UTIL=0.2 NAME=amphionasr-1.7b
unset BASH_ENV https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ALL_PROXY all_proxy
exec bash $PKG/serve.sh tsasr --max-num-seqs 32 > "$4" 2>&1
