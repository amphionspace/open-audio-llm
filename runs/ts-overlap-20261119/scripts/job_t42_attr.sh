#!/bin/bash
# tasks/42 根因：编码器 / LLM 交换对照的评测，一个 8 卡节点跑两个缓存模型，各占 4 卡，套件与守门 v3 相同栈（pack-mtp-cap，
# amphion-eval 84a4540，不复用）：GPU g,g+1 d27/badcase（鼎桥 v4，含机主模式）| g+2 d27/first-other | g+3 pair/first-other-pair，
# 然后 early-v3/handover zh、en。
# usage: job_t42_attr.sh NAME1 T1 NAME2 T2   (logs and status: D/task42-rootcause/attr/T-*)
set -u; umask 000
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
L=$D/task42-rootcause/attr; mkdir -p $L
export PACK=$E/shared/pack-mtp-cap AE_ENV=$D/ae-84a4540-venv NO_REUSE=1 WB_PROXY=http://10.119.18.112:17922
one() { local NAME=$1 T=$2 g=$3 p=$4
  st() { echo "$1 $(date -u +%FT%TZ)" >> $L/$T-status.txt; }
  st "start $NAME on $(hostname -I | cut -d' ' -f1) GPU $g-$((g+3))"
  ( TEMPLATES=$E/configs/delivery-v3 CATALOG=$D/delivery-v3-catalog bash scripts/eval_lanes.sh $NAME $T-badcase $g $p "d27/badcase" > $L/$T-badcase.log 2>&1; st "badcase rc=$?" ) &
  ( TEMPLATES=$E/configs/delivery-v3 CATALOG=$D/delivery-v3-catalog ONE_GPU=1 TS_ONLY=1 bash scripts/eval_lanes.sh $NAME $T-fo $((g+2)) $((p+10)) "d27/first-other" > $L/$T-fo.log 2>&1; st "first-other rc=$?" ) &
  ( TEMPLATES=$E/configs/delivery-v3 CATALOG=$D/delivery-v3-catalog ONE_GPU=1 TS_ONLY=1 bash scripts/eval_lanes.sh $NAME $T-pair $((g+3)) $((p+20)) "pair/first-other-pair" > $L/$T-pair.log 2>&1; st "pair rc=$?"
    TEMPLATES=$E/configs/early-v3 CATALOG=$D/delivery-v3-catalog ONE_GPU=1 TS_ONLY=1 bash scripts/eval_lanes.sh $NAME $T-handover $((g+3)) $((p+30)) "handover/zh handover/en" > $L/$T-handover.log 2>&1; st "handover rc=$?" ) &
  wait; st done; }
cd $E
one $1 $2 0 20100 &
one $3 $4 4 20200 &
wait
