#!/usr/bin/env bash
# Submit job_t41_early.sh for one cached model as a 1-node ACP job on the 4-GPU spec (run through task37-round9/plainenv.sh).
# usage: job_t41_early_submit.sh NAME T
set -u
NAME=$1; T=$2; E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
SCO=/workspace/data/ts-overlap-20261119/sco.sh
source $(dirname "$0")/acp_guard.sh; acp_no_dup AmphionASR-ts-overlap-t41early-$T || exit 5
mkdir -p /workspace/data/ts-overlap-20261119/task41-round11/early && chmod 777 /workspace/data/ts-overlap-20261119/task41-round11/early
timeout 180 bash $SCO acp jobs create --workspace-name=workspace-whai --aec2-name=cluster-whai --job-name=AmphionASR-ts-overlap-t41early-$T \
  --container-image-url=registry.cn-sh-01.sensecore.cn/ccr-wh/amphion-base:amphion-base-20260923072955 --training-framework=pytorch \
  --worker-spec=N3lS.Ii.I60.4 --worker-nodes=1 --priority=NORMAL --quota-type=reserved \
  --storage-mount=01a0c847-3d8d-7b42-8c75-50cbd189bb56:/workspace --command="bash $E/scripts/job_t41_early.sh $NAME $T" 2>&1 \
  | grep -v -i "secret\|access_key" | tail -1
echo "submitted t41early $NAME $T $(date -u +%FT%TZ)"
