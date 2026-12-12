#!/bin/bash
# tasks/42 音频塔折中：两个插值音频塔（配 11.17 的 LLM）各占 4 卡，守门 v3 同栈（pack-mtp-cap，amphion-eval 84a4540，不复用），
# 直接读模型目录（MODEL_DIR）：GPU g d27/first-other | g+1 pair/first-other-pair 后 early-v3 handover zh、en | g+2 d27/zh | g+3 d27/en、d27/es。
# usage: job_t42_interp.sh T1=DIR1 T2=DIR2   (logs and status: D/task42-rootcause/interp/T-*; cache name ts-overlap-t42-T)
set -u; umask 000
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
L=$D/task42-rootcause/interp; mkdir -p $L
export PACK=$E/shared/pack-mtp-cap AE_ENV=$D/ae-84a4540-venv NO_REUSE=1 WB_PROXY=http://10.119.18.112:17922 \
  CATALOG=$D/delivery-v3-catalog ONE_GPU=1 TS_ONLY=1
V3=$E/configs/delivery-v3; EARLY=$E/configs/early-v3
one() { local T=${1%%=*} g=$2 p=$3; export MODEL_DIR=${1#*=}; local N=ts-overlap-t42-$T
  st() { echo "$1 $(date -u +%FT%TZ)" >> $L/$T-status.txt; }
  st "start $MODEL_DIR on $(hostname -I | cut -d' ' -f1) GPU $g-$((g+3))"
  ( TEMPLATES=$V3 bash scripts/eval_lanes.sh $N $T-fo $g $p "d27/first-other" > $L/$T-fo.log 2>&1; st "first-other rc=$?" ) &
  ( TEMPLATES=$V3 bash scripts/eval_lanes.sh $N $T-pair $((g+1)) $((p+10)) "pair/first-other-pair" > $L/$T-pair.log 2>&1; st "pair rc=$?"
    TEMPLATES=$EARLY bash scripts/eval_lanes.sh $N $T-handover $((g+1)) $((p+20)) "handover/zh handover/en" > $L/$T-handover.log 2>&1; st "handover rc=$?" ) &
  ( TEMPLATES=$V3 bash scripts/eval_lanes.sh $N $T-zh $((g+2)) $((p+30)) "d27/zh" > $L/$T-zh.log 2>&1; st "zh rc=$?" ) &
  ( TEMPLATES=$V3 bash scripts/eval_lanes.sh $N $T-enes $((g+3)) $((p+40)) "d27/en d27/es" > $L/$T-enes.log 2>&1; st "enes rc=$?" ) &
  wait; st done; }
cd $E
one $1 0 20100 &
one $2 4 20200 &
wait
