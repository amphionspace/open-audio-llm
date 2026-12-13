#!/bin/bash
# tasks/42：各模型在机主模式串人探针（asr/ts-asr-owner-probe@v1-20261212）上评测，重新归因阶段 2 哪一步训出机主串人。
# 一个 8 卡节点，每卡一条队列（只起 TS 服务），模型按参数顺序轮流分到各条队列；直接读模型目录（MODEL_DIR），不进缓存。
# 开发机上用 GPUS="2 4" LANE_GPU_UTIL=0.15 只占空卡（长音频编码激活在显存池外：0.24 实占 22 GB、0.20 峰值 21 GB，都超 20 GB 上限），WB_PROXY 走本机代理。
# usage: [GPUS="g ..."] [SUITE=probe/owner-tts] job_t42_probe.sh T1=DIR1 T2=DIR2 ...   (logs and status: D/task42-rootcause/probe/T-*; cache name ts-overlap-t42-T)
set -u; umask 000
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
L=$D/task42-rootcause/probe; mkdir -p $L
export PACK=$E/shared/pack-mtp-cap AE_ENV=$D/ae-84a4540-venv NO_REUSE=1 WB_PROXY=${WB_PROXY:-http://10.119.18.112:17922} \
  TEMPLATES=$E/configs/t42-probe CATALOG=/workspace/data/registry/catalog ONE_GPU=1
[ "${ASR_ONLY:-0}" = 1 ] && export ASR_ONLY=1 || export TS_ONLY=1  # plain-ASR suites (probe/allspk) need the ASR server
st() { echo "$2 $(date -u +%FT%TZ)" >> $L/$1-status.txt; }
# 显存预算（open-audio-llm gpu_guard）：有预算的主机上必须在 `open-audio-llm gpu-guard run --need-mib 实测峰值` 下跑，
# 每个模型起服务前等上一个放完显存。OAL_SRC 指向含 gpu_guard 的 open-audio-llm 源码（默认共享 main）。
OAL_PY="env PYTHONPATH=${OAL_SRC:-/workspace/workspace/mingdong/repo/open-audio-llm/src} /workspace/workspace/mingdong/repo/open-audio-llm/.venv/bin/python"
$OAL_PY -c "import sys; from open_audio_llm.gpu_guard import policy; sys.exit(10 if policy() else 11)"; budget=$?
if [ $budget != 11 ]; then  # budgeted host, or the check itself failed: never run unguarded
  [ -n "${OPEN_AUDIO_LLM_GPU_GUARD_ROOT:-}" ] || { echo "GPU-budgeted host (or no gpu_guard: $budget): run under open-audio-llm gpu-guard run" >&2; exit 4; }
  WAIT_FREE=1
fi
SUITE=${SUITE:-probe/owner}
cd $E; G=(${GPUS:-0 1 2 3 4 5 6 7})
for q in ${!G[@]}; do g=${G[$q]}
  ( i=0; for x in "$@"; do
      [ $((i % ${#G[@]})) = $q ] && { T=${x%%=*}; st $T "start ${x#*=} GPU $g"
        [ -n "${WAIT_FREE:-}" ] && $OAL_PY -m open_audio_llm.cli gpu-guard wait-free --gpus $g --timeout 300 >> $L/$T-probe.log 2>&1
        MODEL_DIR=${x#*=} bash scripts/eval_lanes.sh ts-overlap-t42-$T $T-probe $g $((20500 + 10 * g)) "$SUITE" > $L/$T-probe.log 2>&1
        st $T "probe rc=$?"; st $T done; }
      i=$((i + 1)); done ) &
done
wait
