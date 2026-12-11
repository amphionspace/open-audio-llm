#!/bin/bash
# tasks/41 中途早检 on one ACP node (4-GPU spec): the turn-taking checks of one cached model on the gate-v3 stack
# (pack-mtp-cap, amphion-eval 84a4540, no reuse), TS server only, one GPU per suite: GPU 0 early-v3/handover/zh, en
# (the handover and absent splits of v20 / en v4) | GPU 1 delivery-v3/lsm/lsm (LibriSpeechMix 2mix / 3mix).
# usage: job_t41_early.sh NAME T   (logs and status: D/task41-round11/early/T-*)
set -u; umask 000
NAME=$1; T=$2
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
L=$D/task41-round11/early; mkdir -p $L
export PACK=$E/shared/pack-mtp-cap AE_ENV=$D/ae-84a4540-venv NO_REUSE=1 WB_PROXY=http://10.119.18.112:17922 ONE_GPU=1 TS_ONLY=1
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/$T-status.txt; }
cd $E; st "start $NAME on $(hostname -I | cut -d' ' -f1)"
( TEMPLATES=$E/configs/early-v3 CATALOG=$D/delivery-v3-catalog bash scripts/eval_lanes.sh $NAME $T 0 19960 "handover/zh handover/en" \
    > $L/$T-handover.log 2>&1; st "handover rc=$?" ) &
( TEMPLATES=$E/configs/delivery-v3 CATALOG=/workspace/workspace/mingdong/repo/adc-public-ts/catalog bash scripts/eval_lanes.sh $NAME $T-lsm 1 19970 \
    "lsm/lsm" > $L/$T-lsm.log 2>&1; st "lsm rc=$?" ) &
wait; st done
