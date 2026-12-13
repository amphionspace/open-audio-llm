#!/usr/bin/env bash
# Submit job_dv3_rest.sh as a 1-node ACP job (run through task37-round9/plainenv.sh). SPEC defaults to 4 GPUs.
# usage: [SPEC=.. PACK=DIR SERVE_PY=python] job_dv3_rest_submit.sh JOBTAG SUB "NAME T gpu port suites|..."
set -u
JT=$1; SUB=$2; LANES=$3; E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
SCO=/workspace/data/ts-overlap-20261119/sco.sh
source $(dirname "$0")/acp_guard.sh; acp_no_dup AmphionASR-ts-overlap-dv3rest-$JT || exit 5
mkdir -p /workspace/data/ts-overlap-20261119/$SUB && chmod 777 /workspace/data/ts-overlap-20261119/$SUB
printf -v startup '%q ' env "PACK=${PACK:-}" "SERVE_PY=${SERVE_PY:-}" bash "$E/scripts/job_dv3_rest.sh" "$SUB" "$LANES"
timeout 180 bash $SCO acp jobs create --workspace-name=workspace-whai --aec2-name=cluster-whai --job-name=AmphionASR-ts-overlap-dv3rest-$JT \
  --container-image-url=registry.cn-sh-01.sensecore.cn/ccr-wh/amphion-base:amphion-base-20260923072955 --training-framework=pytorch \
  --worker-spec=${SPEC:-N3lS.Ii.I60.4} --worker-nodes=1 --priority=NORMAL --quota-type=reserved \
  --storage-mount=01a0c847-3d8d-7b42-8c75-50cbd189bb56:/workspace --command="$startup" 2>&1 \
  | grep -v -i "secret\|access_key" | tail -1
echo "submitted dv3rest $JT $(date -u +%FT%TZ)"
