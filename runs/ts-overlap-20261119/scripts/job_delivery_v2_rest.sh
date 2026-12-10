#!/bin/bash
# Resume the lanes a suspended job_delivery_v2.sh run did not finish (same env, same run tags; logs eval-<tag>-rest.log).
# usage: [PACK=.. SERVE_PY=.. MODEL_DIR=..] job_delivery_v2_rest.sh NAME T SUB "tag gpu port suites|tag gpu port suites"
set -u; umask 000
NAME=$1; T=$2; SUB=$3; LANES=$4
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
L=$D/$SUB/gate-$T-dv2/logs; mkdir -p $L
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
for _ in $(seq 90); do bash $AEM fetch $NAME > /dev/null 2>&1 && break; sleep 60; done
export PACK=${PACK:-$E/shared/pack-mtp-cap} AE_ENV=$D/ar-baseline/ae-ca7d87f-venv NO_REUSE=1 WB_PROXY=http://10.119.18.112:17922
export TEMPLATES=$E/configs/delivery-v2 CATALOG=/workspace/data/registry/catalog
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
cd $E; st "rest start [$LANES]"
IFS='|' read -ra LS <<< "$LANES"
# a resumed lane keeps the tag of a job_delivery_v2.sh lane (the report maps runs by tag; 12-10: pt-pt2 had to be redone)
for l in "${LS[@]}"; do read -r tag _ <<< "$l"
  grep -qE "(^|[(;&]) *run $tag [0-9]" scripts/job_delivery_v2.sh || { st "refused: $tag is not a lane of job_delivery_v2.sh"; exit 4; }; done
for l in "${LS[@]}"; do read -r tag gpu port suites <<< "$l"
  ( bash scripts/eval_lanes.sh $NAME $T-$tag $gpu $port "$suites" > $L/eval-$tag-rest.log 2>&1; st "$tag rest rc=$?" ) &
done; wait; st done
