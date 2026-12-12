#!/bin/bash
# Delivery gate v3 on one node (8 GPUs): configs/delivery-v3 (scripts/make_delivery_v3.py; eval sets of the 12-10 benchmark
# audit) scored with amphion-eval 84a4540 (0.16.0: badcase v4 number/leak checks, silence_leak on the new labels).
# Same serving stack as v2 (vLLM 0.18 pack-mtp-cap unless PACK/SERVE_PY/MODEL_DIR say otherwise), NO_REUSE=1.
# Chains: GPU 0-3 d27 (two lanes) | GPU 4-5 Arabic -> Portuguese | GPU 6-7 zh v20 -> meeting -> pair -> ctx-v2 -> LSM.
# usage: [PACK=DIR SERVE_PY=python MODEL_DIR=DIR] job_delivery_v3.sh NAME T [SUB]   (logs in D/SUB/gate-T-dv3/logs)
set -u; umask 000
NAME=$1; T=$2; SUB=${3:-delivery-v3}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
L=$D/$SUB/gate-$T-dv3/logs; mkdir -p $L
echo "node ip $(hostname -I) $(date -u +%FT%TZ)" > $L/node-0.txt
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
if [ -z "${MODEL_DIR:-}" ]; then  # MODEL_DIR is served as is (eval_lanes.sh), no cache entry needed
  for _ in $(seq 90); do bash $AEM fetch $NAME > /dev/null 2>&1 && break; sleep 60; done
  bash $AEM fetch $NAME > /dev/null 2>&1 || { echo "$NAME not cached $(date -u +%FT%TZ)" >> $L/status.txt; exit 3; }
fi
export PACK=${PACK:-$E/shared/pack-mtp-cap} AE_ENV=$D/ae-84a4540-venv NO_REUSE=1 WB_PROXY=http://10.119.18.112:17922
export TEMPLATES=$E/configs/delivery-v3 CATALOG=$D/delivery-v3-catalog  # registry catalog 12-10 + tdtech_badcase v4 (not yet in the registry)
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
run() { local tag=$1 gpu=$2 port=$3; shift 3; bash scripts/eval_lanes.sh $NAME $T-$tag $gpu $port "$@" > $L/eval-$tag.log 2>&1; st "$tag rc=$?"; }
cd $E; st start
( run d27 0 19800 \
    "d27/hotword-bench d27/en d27/police d27/hotword-bench-es d27/first-other d27/babble4 d27/es d27/babble3 d27/police-single d27/customer-hotwords d27/scene-asr d27/babble-es d27/crosslingual-en" \
    "d27/asr-benchmark d27/ts-hotwords d27/ts-hotwords-es d27/crosslingual-es d27/customer-ts d27/customer-asr d27/crosslingual d27/chime4 d27/es-asr d27/scene-ts d27/ctx-v1 d27/badcase" ) &
( run ar 4 19870 "ar/tsar ar/arhw ar/arasr ar/tsarhot ar/xlar ar/arbab"; run pt 4 19880 "pt/tspt pt/ptbab pt/ptasr pt/pthw pt/tshotpt pt/xlpt" ) &
( run zh 6 19860 "d27/zh"; run meeting 6 19740 "meeting/a4ramc meeting/alibase meeting/alinear meeting/alisnr"
  run pair 6 19890 "pair/first-other-pair"; run ctx 6 19790 "ctx/context-correction-v2"
  CATALOG=/workspace/workspace/mingdong/repo/adc-public-ts/catalog TS_ONLY=1 run lsm 6 19900 "lsm/lsm" ) &
wait; st done
