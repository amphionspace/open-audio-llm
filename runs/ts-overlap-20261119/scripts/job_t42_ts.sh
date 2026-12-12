#!/bin/bash
# tasks/42 根因：补齐交换对照在合成 TS 集上的 2×2（12.05 相对 11.17 的 TS 收益来自音频塔还是 LLM）。一个 8 卡节点跑两个缓存模型，
# 各占 3 卡，守门 v3 同栈（pack-mtp-cap，amphion-eval 84a4540，不复用）：GPU g d27/zh | g+1 d27/en | g+2 d27/es。
# usage: job_t42_ts.sh NAME1 T1 NAME2 T2   (logs and status: D/task42-rootcause/ts/T-*)
set -u; umask 000
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
L=$D/task42-rootcause/ts; mkdir -p $L
export PACK=$E/shared/pack-mtp-cap AE_ENV=$D/ae-84a4540-venv NO_REUSE=1 WB_PROXY=http://10.119.18.112:17922 \
  TEMPLATES=$E/configs/delivery-v3 CATALOG=$D/delivery-v3-catalog ONE_GPU=1 TS_ONLY=1
one() { local NAME=$1 T=$2 g=$3 p=$4 k=0
  st() { echo "$1 $(date -u +%FT%TZ)" >> $L/$T-status.txt; }
  st "start $NAME on $(hostname -I | cut -d' ' -f1) GPU $g-$((g+2))"
  for s in zh en es; do
    ( bash scripts/eval_lanes.sh $NAME $T-$s $((g+k)) $((p+10*k)) "d27/$s" > $L/$T-$s.log 2>&1; st "$s rc=$?" ) &
    k=$((k+1))
  done
  wait; st done; }
cd $E
one $1 $2 0 20100 &
one $3 $4 4 20200 &
wait
