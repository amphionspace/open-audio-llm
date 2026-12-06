#!/usr/bin/env bash
# tasks/36: th-asr-test@v2-20261206 (the v1 set had one supervision past its audio; make_ml_templates.py REPLACED) for
# several cached models at once, on the stack of job_ml_baseline.sh. The suite only uses the plain ASR server, so each
# model gets one GPU (eval_lanes.sh ASR_ONLY=1) and the models run side by side.
# usage: job_ml_thasr.sh NAME1,NAME2,... TAG [SUB]   (submitted by job_t31_gate_submit.sh "NAME1,NAME2" TAG job_ml_thasr.sh
# ml-baseline; logs under /workspace/data/ts-overlap-20261119/SUB/gate-TAG/logs, suite logs in configs/eval-TAG-<i>/logs)
set -u; umask 000
NAMES=$1; T=$2; SUB=${3:-ml-baseline}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
O=/workspace/data/ts-overlap-20261119/$SUB/gate-$T; L=$O/logs
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
echo "node ip $(hostname -I) $(date -u +%FT%TZ)" > $L/node-0.txt
export PACK=$E/shared/pack-mtp-cap AE_ENV=/workspace/data/ts-overlap-20261119/ml-baseline/ae-c9a16e1-venv NO_REUSE=1 ASR_ONLY=1
export WB_PROXY=http://10.119.18.112:17922
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
cd $E; st start
i=0; pids=()
for NAME in ${NAMES//,/ }; do
  bash $AEM fetch $NAME > /dev/null 2>&1 || { st "$NAME not cached"; exit 3; }
  TEMPLATES=$E/configs/ml-templates bash scripts/eval_lanes.sh $NAME $T-$i $i $((19850 + 100 * i)) "ml/thasr" > $L/eval-$i.log 2>&1 &
  pids+=($!); i=$((i + 1))
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
st "thasr rc=$rc"; st done
