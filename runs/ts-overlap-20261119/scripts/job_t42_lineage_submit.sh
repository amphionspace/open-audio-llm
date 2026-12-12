#!/usr/bin/env bash
# Submit job_t42_lineage.sh (checkpoint dirs) as a 1-node ACP job, 8-GPU spec unless SPEC (e.g. N3lS.Ii.I60.4) (run through task37-round9/plainenv.sh).
# usage: job_t42_lineage_submit.sh TAG T1=DIR1 ...
set -u
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; SCO=/workspace/data/ts-overlap-20261119/sco.sh
TAG=$1; shift; J=AmphionASR-ts-overlap-t42lineage-$TAG
source $(dirname "$0")/acp_guard.sh; acp_no_dup $J || exit 5
mkdir -p /workspace/data/ts-overlap-20261119/task42-rootcause/lineage && chmod 777 /workspace/data/ts-overlap-20261119/task42-rootcause/lineage
timeout 180 bash $SCO acp jobs create --workspace-name=workspace-whai --aec2-name=cluster-whai --job-name=$J \
  --container-image-url=registry.cn-sh-01.sensecore.cn/ccr-wh/amphion-base:amphion-base-20260923072955 --training-framework=pytorch \
  --worker-spec=${SPEC:-N3lS.Ii.I60.94c944g} --worker-nodes=1 --priority=NORMAL --quota-type=reserved \
  --storage-mount=01a0c847-3d8d-7b42-8c75-50cbd189bb56:/workspace --command="bash $E/scripts/job_t42_lineage.sh $*" 2>&1 \
  | grep -v -i "secret\|access_key" | tail -1
echo "submitted t42lineage $TAG $* $(date -u +%FT%TZ)"
