#!/usr/bin/env bash
# Next-round baseline (handoff: "打分改 v7、基线重跑"): one cached model on the 34 ru/ja/ko/id/th eval sets
# (configs/ml-templates, make_ml_templates.py) as a 1-node ACP job, on the gate stack of job_t34_gate_pt.sh
# (shared/pack-mtp-cap, no MTP, no prediction reuse) but scored by amphion-eval c9a16e1 (0.16.0: these sets and native
# scoring v7, Korean/Thai by character) from its own --system-site-packages venv. Four lanes balanced by request count.
# usage: job_ml_baseline.sh NAME TAG [SUB]   (submitted by job_t31_gate_submit.sh NAME TAG job_ml_baseline.sh ml-baseline;
# logs under /workspace/data/ts-overlap-20261119/SUB/gate-TAG/logs)
set -u; umask 000
NAME=$1; T=$2; SUB=${3:-ml-baseline}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
O=/workspace/data/ts-overlap-20261119/$SUB/gate-$T; L=$O/logs
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
echo "node ip $(hostname -I) $(date -u +%FT%TZ)" > $L/node-0.txt
# no wait for W&B admission: the suites record offline and upload afterwards (eval_lanes.sh)
bash $AEM fetch $NAME > /dev/null 2>&1 || { echo "$NAME not cached $(date -u +%FT%TZ)" >> $L/status.txt; exit 3; }
export PACK=$E/shared/pack-mtp-cap AE_ENV=/workspace/data/ts-overlap-20261119/ml-baseline/ae-c9a16e1-venv NO_REUSE=1
export WB_PROXY=http://10.119.18.112:17922
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
cd $E; st start
TEMPLATES=$E/configs/ml-templates bash scripts/eval_lanes.sh $NAME $T 0 19850 \
  "ml/idasr ml/tsthv1 ml/tsidv1 ml/ruhw ml/jahw ml/idhw ml/thbab ml/kobab ml/xlru" \
  "ml/thasr ml/tsidv2 ml/tskov1 ml/tskohot ml/tsthhot ml/thhw ml/kohw ml/xlth" \
  "ml/jaasr ml/tsruv2 ml/tskov2 ml/tsjav1 ml/tsjahot ml/tsidhot ml/tsruhot ml/rubab ml/idbab ml/xlid" \
  "ml/ruasr ml/tsthv2 ml/tsjav2 ml/tsruv1 ml/koasr ml/jabab ml/xlja" > $L/eval.log 2>&1
st "ml rc=$?"; st done
