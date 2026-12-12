#!/bin/bash
# tasks/42 根因：阶段 2 各配方的终点（任务 32 各臂）在鼎桥 v4（含机主模式）上逐个评测，找机主混入是哪一步训出来的。
# 一个 8 卡节点，每个模型 2 卡（d27/badcase 要普通识别 + TS 两个服务），同时 4 个；直接读 checkpoint 目录（MODEL_DIR），不进缓存。
# usage: job_t42_lineage.sh T1=DIR1 T2=DIR2 ...   (logs and status: D/task42-rootcause/lineage/T-*)
set -u; umask 000
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
L=$D/task42-rootcause/lineage; mkdir -p $L
export PACK=$E/shared/pack-mtp-cap AE_ENV=$D/ae-84a4540-venv NO_REUSE=1 WB_PROXY=http://10.119.18.112:17922
export TEMPLATES=$E/configs/delivery-v3 CATALOG=$D/delivery-v3-catalog
st() { echo "$2 $(date -u +%FT%TZ)" >> $L/$1-status.txt; }
cd $E; slot=0; port=20300
for x in "$@"; do
  T=${x%%=*}; DIR=${x#*=}
  ( st $T "start $DIR GPU $slot"; MODEL_DIR=$DIR bash scripts/eval_lanes.sh ts-overlap-t42-$T $T-badcase $slot $port "d27/badcase" > $L/$T-badcase.log 2>&1
    st $T "badcase rc=$?"; st $T done ) &
  slot=$((slot + 2)); port=$((port + 10))
  if [ $slot -ge 8 ]; then wait; slot=0; fi
done
wait
