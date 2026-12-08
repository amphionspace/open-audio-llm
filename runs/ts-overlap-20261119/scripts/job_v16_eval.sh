#!/usr/bin/env bash
# ts-asr-benchmark only (configs/delivery-v2/$BENCH; BENCH=v17 from 12-08, v16 kept for the 12-07 baselines), ACP 1 node: one model per GPU (TS server only, whole card), in
# parallel; same gate stack as job_delivery_v2.sh (pack-mtp-cap, amphion-eval ca7d87f / v6, no reuse). TAG = <T>-$BENCH as in
# the delivery suite, so these runs double as its benchmark part.
# usage: [BENCH=v16|v17] job_v16_eval.sh SUB NAME:T [NAME:T ...]   (logs in /workspace/data/ts-overlap-20261119/SUB/logs)
set -u; umask 000
SUB=$1; shift; BENCH=${BENCH:-v17}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
L=$D/$SUB/logs; mkdir -p $L
echo "node ip $(hostname -I) $(date -u +%FT%TZ)" > $L/node-0.txt
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
export PACK=$E/shared/pack-mtp-cap AE_ENV=$D/ar-baseline/ae-ca7d87f-venv NO_REUSE=1 WB_PROXY=http://10.119.18.112:17922
export TEMPLATES=$E/configs/delivery-v2 CATALOG=/workspace/data/registry/catalog ONE_GPU=1 TS_ONLY=1 LANE_GPU_UTIL=0.85
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
cd $E; st start; g=0
for nt in "$@"; do
  NAME=${nt%%:*}; T=${nt#*:}
  ( bash $AEM fetch $NAME > /dev/null 2>&1 || { st "$T fetch failed"; exit 3; }
    bash scripts/eval_lanes.sh $NAME $T-$BENCH $g $((19960 + 10 * g)) "$BENCH/ts-asr-benchmark-$BENCH" > $L/eval-$T.log 2>&1; st "$T rc=$?" ) &
  g=$((g + 1))
done
wait; st done
