#!/bin/bash
# tasks/42：各模型在机主模式串人探针（asr/ts-asr-owner-probe@v1-20261212）上评测，重新归因阶段 2 哪一步训出机主串人。
# 一个 8 卡节点，每卡一条队列（只起 TS 服务），模型按参数顺序轮流分到各条队列；直接读模型目录（MODEL_DIR），不进缓存。
# 开发机上用 GPUS="2 4" LANE_GPU_UTIL=0.15 只占空卡（长音频编码激活在显存池外：0.24 实占 22 GB、0.20 峰值 21 GB，都超 20 GB 上限），WB_PROXY 走本机代理。
# usage: [GPUS="g ..."] job_t42_probe.sh T1=DIR1 T2=DIR2 ...   (logs and status: D/task42-rootcause/probe/T-*; cache name ts-overlap-t42-T)
set -u; umask 000
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
L=$D/task42-rootcause/probe; mkdir -p $L
export PACK=$E/shared/pack-mtp-cap AE_ENV=$D/ae-84a4540-venv NO_REUSE=1 WB_PROXY=${WB_PROXY:-http://10.119.18.112:17922} \
  TEMPLATES=$E/configs/t42-probe CATALOG=/workspace/data/registry/catalog ONE_GPU=1 TS_ONLY=1
st() { echo "$2 $(date -u +%FT%TZ)" >> $L/$1-status.txt; }
cd $E; G=(${GPUS:-0 1 2 3 4 5 6 7})
for q in ${!G[@]}; do g=${G[$q]}
  ( i=0; for x in "$@"; do
      [ $((i % ${#G[@]})) = $q ] && { T=${x%%=*}; st $T "start ${x#*=} GPU $g"
        MODEL_DIR=${x#*=} bash scripts/eval_lanes.sh ts-overlap-t42-$T $T-probe $g $((20500 + 10 * g)) "probe/owner" > $L/$T-probe.log 2>&1
        st $T "probe rc=$?"; st $T done; }
      i=$((i + 1)); done ) &
done
wait
