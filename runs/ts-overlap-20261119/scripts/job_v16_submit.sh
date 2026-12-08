#!/usr/bin/env bash
# Submit job_v16_eval.sh as a 1-node ACP job (run through task37-round9/plainenv.sh).
# usage: [SPEC=N3lS.Ii.I60.4] [BENCH=v16|v17, default v17] job_v16_submit.sh SUB NAME:T ...   (SPEC: 4-GPU spec when <= 4 models; default whole node)
set -u
SUB=$1; shift; E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
SCO=/workspace/workspace/mingdong/.claude/tmp/claude-1001/-workspace-workspace-mingdong-repo-open-audio-llm/318bdda7-689c-4e40-984e-5390ca3a2d12/scratchpad/sco.sh
mkdir -p /workspace/data/ts-overlap-20261119/$SUB/logs && chmod -R 777 /workspace/data/ts-overlap-20261119/$SUB
timeout 180 bash $SCO acp jobs create --workspace-name=workspace-whai --aec2-name=cluster-whai --job-name=AmphionASR-ts-overlap-$SUB \
  --container-image-url=registry.cn-sh-01.sensecore.cn/ccr-wh/amphion-base:amphion-base-20260923072955 --training-framework=pytorch \
  --worker-spec=${SPEC:-N3lS.Ii.I60.94c944g} --worker-nodes=1 --priority=NORMAL --quota-type=reserved \
  --storage-mount=01a0c847-3d8d-7b42-8c75-50cbd189bb56:/workspace --command="BENCH=${BENCH:-v17} bash $E/scripts/job_v16_eval.sh $SUB $*" 2>&1 \
  | grep -v -i "secret\|access_key" | tail -2
echo "submitted $SUB $* $(date -u +%FT%TZ)"
