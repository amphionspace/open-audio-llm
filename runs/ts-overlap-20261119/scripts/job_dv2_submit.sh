#!/usr/bin/env bash
# Submit job_delivery_v2.sh for one cached model as a 1-node ACP job (run through task37-round9/plainenv.sh).
# usage: [PACK=DIR SERVE_PY=python MODEL_DIR=DIR] job_dv2_submit.sh NAME T [SUB]
set -u
NAME=$1; T=$2; SUB=${3:-delivery-v2}; E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
SCO=/workspace/workspace/mingdong/.claude/tmp/claude-1001/-workspace-workspace-mingdong-repo-open-audio-llm/318bdda7-689c-4e40-984e-5390ca3a2d12/scratchpad/sco.sh
mkdir -p /workspace/data/ts-overlap-20261119/$SUB/gate-$T-dv2/logs && chmod -R 777 /workspace/data/ts-overlap-20261119/$SUB/gate-$T-dv2
timeout 180 bash $SCO acp jobs create --workspace-name=workspace-whai --aec2-name=cluster-whai --job-name=AmphionASR-ts-overlap-dv2-$T-1node \
  --container-image-url=registry.cn-sh-01.sensecore.cn/ccr-wh/amphion-base:amphion-base-20260923072955 --training-framework=pytorch \
  --worker-spec=N3lS.Ii.I60.94c944g --worker-nodes=1 --priority=NORMAL --quota-type=reserved \
  --storage-mount=01a0c847-3d8d-7b42-8c75-50cbd189bb56:/workspace --command="${PACK:+PACK=$PACK }${SERVE_PY:+SERVE_PY=$SERVE_PY }${MODEL_DIR:+MODEL_DIR=$MODEL_DIR }bash $E/scripts/job_delivery_v2.sh $NAME $T $SUB" 2>&1 \
  | grep -v -i "secret\|access_key" | tail -2
echo "submitted dv2 $NAME $T $(date -u +%FT%TZ)"
