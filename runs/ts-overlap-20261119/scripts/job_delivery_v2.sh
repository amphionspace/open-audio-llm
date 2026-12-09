#!/usr/bin/env bash
# Delivery suite v2 (user 12-07: every update must reflect new problems and cover everything delivered), ACP 1 node: every
# delivery check in one job on the gate stack (pack-mtp-cap, no MTP, amphion-eval ca7d87f / v6, no reuse):
#   d27 (the 27 delivery suites, 11.17's delivery config, kept for history) + task 31's gates (asrfull = blank stratum,
#   core, scene, es, the four meeting suites) + Arabic (7) + context-correction v2 + Portuguese (6) + the enrollment-paired
#   eval (ts-asr-first-other-pair, new 12-07) + ts-asr-benchmark v17 (configs/delivery-v2/v17; v16 until 12-08).
# Each part keeps the TAG suffix of the old gate jobs (<T>-d27, <T>-t31gates-asrfull|core|scene|es|meeting, <T>-ar-ar,
# <T>-ar-ctxv2, <T>-pt-pt), so g3_compare.py / map_gate_runs.py / t34_ar_retention.py / t34_pt_report.py read the runs
# unchanged; new parts: <T>-pair, <T>-v17. Three chains on the node, balanced by round 8's durations (about 90 min):
#   GPU 0-3: d27 (two lanes) -> v17 | Arabic -> Portuguese;  GPU 4-5: asrfull -> pair;  GPU 6-7: meeting -> core -> scene -> es -> ctx-v2.
# Templates: configs/delivery-v2 (symlinks to the existing template dirs). New languages join when they enter a recipe.
# usage: [PACK=DIR SERVE_PY=python MODEL_DIR=DIR] job_delivery_v2.sh NAME T [SUB]   (defaults: the vLLM 0.18 gate stack;
#   a vLLM 0.32 package: PACK=<package> SERVE_PY=<vllm-serving-032 python> MODEL_DIR=<package>/model)   (NAME = ae model-cache name, T = tag stem; logs in SUB/gate-T-dv2/logs)
set -u; umask 000
NAME=$1; T=$2; SUB=${3:-delivery-v2}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
L=$D/$SUB/gate-$T-dv2/logs; mkdir -p $L
echo "node ip $(hostname -I) $(date -u +%FT%TZ)" > $L/node-0.txt
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
for _ in $(seq 90); do bash $AEM fetch $NAME > /dev/null 2>&1 && break; sleep 60; done
bash $AEM fetch $NAME > /dev/null 2>&1 || { echo "$NAME not cached $(date -u +%FT%TZ)" >> $L/status.txt; exit 3; }
export PACK=${PACK:-$E/shared/pack-mtp-cap} AE_ENV=$D/ar-baseline/ae-ca7d87f-venv NO_REUSE=1 WB_PROXY=http://10.119.18.112:17922
export TEMPLATES=$E/configs/delivery-v2 CATALOG=/workspace/data/registry/catalog
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
run() { local tag=$1 gpu=$2 port=$3; shift 3; bash scripts/eval_lanes.sh $NAME $T-$tag $gpu $port "$@" > $L/eval-$tag.log 2>&1; st "$tag rc=$?"; }
V17=$(cd $E/configs/delivery-v2 && ls v17/after-training-*.yaml 2>/dev/null | sed 's#v17/after-training-\(.*\)\.yaml#v17/\1#' | tr '\n' ' ')
cd $E; st "start v17=[${V17}]"
( run d27 0 19800 \
    "d27/hotword-bench d27/ts-en d27/police d27/hotword-bench-es d27/first-other d27/babble4 d27/ts-es-v1 d27/ts-es-v2 d27/babble3 d27/police-single d27/customer-hotwords d27/scene-asr d27/babble-es d27/crosslingual-en" \
    "d27/asr-benchmark d27/v12 d27/ts-hotwords d27/ts-hotwords-es d27/crosslingual-es d27/customer-ts d27/customer-asr d27/crosslingual d27/chime4 d27/es-asr d27/scene-ts d27/ctx-v1 d27/badcase"
  ( [ -n "$V17" ] && run v17 0 19860 "$V17" ) &
  ( run ar-ar 2 19870 "ar/tsarv1 ar/arhw ar/arasr ar/tsarhot ar/tsarv2 ar/xlar ar/arbab"; run pt-pt 2 19880 "pt/tsptv2 pt/ptbab pt/ptasr pt/pthw pt/tshotpt pt/xlpt" ) &
  wait ) &
( run t31gates-asrfull 4 19700 "eval-v18avg3-ckpt400-asrfull/asrfull"; run pair 4 19890 "pair/first-other-pair" ) &
( run t31gates-meeting 6 19740 "meeting/a4ramc meeting/alibase meeting/alinear meeting/alisnr"
  run t31gates-core 6 19710 "eval-sumfull-es116-core/v12 eval-sumfull-es116-core/tsen eval-sumfull-es116-core/custts"
  run t31gates-scene 6 19720 "eval-cand-soup/scene-asr-asronly-data"
  run t31gates-es 6 19730 "eval-v18a-es116inc/esasr eval-v18a-es116inc/tses"
  run ar-ctxv2 6 19790 "eval-k0grpo-avg3/context-correction-v2" ) &
wait; st done
