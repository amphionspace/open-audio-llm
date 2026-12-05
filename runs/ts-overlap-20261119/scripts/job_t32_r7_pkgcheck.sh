#!/usr/bin/env bash
# tasks/32 round-7 delivery, ACP 1 node (12-05):
#  GPUs 0-3  package self-check: the delivery package served by its own serve.sh with its defaults (MTP k=2, output cap
#            on), scored like the gate (amphion-eval ca7d87f / scoring v6, no reuse); compare with the gate's runs.
#  GPUs 4-5  stage 1 (step 30k) on ctx-v1 and first-other, the two suites stage 2 regressed on and stage 1 never ran
#            (gate stack: shared/pack-mtp-cap, no MTP): is the regression from stage 1 or stage 2?
#  GPUs 6-7  lang_logprob_probe.py on GigaSpeech blank/speech strata for 11.17, stage 1, round 6, round 7.
# usage: job_t32_r7_pkgcheck.sh PKG_DIR TAG [SUB]   (logs under /workspace/data/ts-overlap-20261119/SUB/gate-TAG/logs)
set -u; umask 000
N=$1; T=$2; SUB=${3:-task32-stage2}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
O=/workspace/data/ts-overlap-20261119/$SUB/gate-$T; L=$O/logs; mkdir -p $O/probe
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
ENVS=/workspace/workspace/mingdong/miniconda3/envs; VPY=$ENVS/vllm-serving/bin/python
AE_ENV=/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv
echo "node ip $(hostname -I) $(date -u +%FT%TZ)" > $L/node-0.txt
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
export AE_ENV NO_REUSE=1 WB_PROXY=http://10.119.18.112:17922
cd $E; st start
( PACK=$N MODEL_DIR=$N/model LANE_MTP_TOKENS=2 TEMPLATES=$E/configs/d27-templates \
    bash scripts/eval_lanes.sh amphionasr-ar-r7-pkg $T-d27 0 19900 "d27/v12 d27/es-asr d27/ts-en" > $L/eval-pkg-d27.log 2>&1
  st "pkg-d27 rc=$?" ) &
( sleep 30; PACK=$N MODEL_DIR=$N/model LANE_MTP_TOKENS=2 TEMPLATES=$E/configs/ar-templates \
    bash scripts/eval_lanes.sh amphionasr-ar-r7-pkg $T-ar 2 19920 "ar/arasr ar/tsarv1" > $L/eval-pkg-ar.log 2>&1
  st "pkg-ar rc=$?" ) &
( sleep 60; PACK=$E/shared/pack-mtp-cap TEMPLATES=$E/configs/d27-templates \
    bash scripts/eval_lanes.sh ts-overlap-t31-dialog-s30000 $T-s1 4 19940 "d27/ctx-v1 d27/first-other" > $L/eval-s1.log 2>&1
  st "s1 rc=$?" ) &
DC=/workspace/data/ae-runs/ts-overlap-t32-noctxr7-s19332/runs/run-20261205T025012Z-f3294c6e/data-config.yaml
STRATA=$E/tasks/34-stage3-llm-portuguese/cause-1204/gigaspeech-test-empty-strata-v1.tsv
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export AUDIO_DATA_CATALOG=/workspace/data/registry/catalog AUDIO_DATA_ROOTS_FILE=/workspace/data/registry/roots.json
probe() { local g=$1 p=$2 name=$3 m a
  m=$(bash $AEM fetch $name) || { echo "fetch $name failed"; return 2; }
  CUDA_VISIBLE_DEVICES=$g MODEL=$m PYTHON=$VPY PORT=$p NAME=probe-$p GPU_UTIL=0.8 AMPHION_MTP_TOKENS=0 \
    setsid bash $E/shared/pack-mtp-cap/serve.sh asr --max-num-seqs 64 > $L/serve-probe-$p.log 2>&1 & a=$!
  until curl -s -m 5 http://127.0.0.1:$p/v1/models > /dev/null; do kill -0 $a 2>/dev/null || { echo "probe server $name died"; return 1; }; sleep 15; done
  env -u PYTHONPATH $AE_ENV/bin/python $E/scripts/lang_logprob_probe.py $DC $STRATA http://127.0.0.1:$p probe-$p $O/probe/$name.jsonl \
    > $L/probe-$name.log 2>&1; local r=$?
  kill -TERM -$a; wait $a 2>/dev/null; while pgrep -g $a > /dev/null; do sleep 5; done
  echo "probe $name rc=$r $(date -u +%FT%TZ)"; return $r; }
( probe 6 19960 whitebox-merge-v18a-es116inc; probe 6 19960 ts-overlap-t31-dialog-s30000 ) > $L/probe-a.log 2>&1 &
( sleep 20; probe 7 19970 ts-overlap-t32-noctxr6-s18947; probe 7 19970 ts-overlap-t32-noctxr7-s19332 ) > $L/probe-b.log 2>&1 &
wait; st done
