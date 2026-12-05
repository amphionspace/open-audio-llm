#!/usr/bin/env bash
# tasks/31: submit job_t31_gate.sh NAME TAG as a 1-node ACP job, then admit its node on this dev machine's W&B forwarder
# 10.119.18.112:17922 (-> local proxy 7890), keeping the IPs already admitted, and raise wandb-ready (as job_t31_submit.sh).
# SCRIPT / SUB pick another 1-node gate job and its log root (tasks/32: job_t31_gate.sh or job_t32_gate_ar.sh, task32-stage2).
# Several of these may wait at once: the forwarder restart (read the allow list, restart with one IP more) runs under a
# lock on local tmpfs, so one admission never drops another's IP.
# JOB_NAME overrides the ACP display name (it must start with AmphionASR-).
# usage (dev machine, background): job_t31_gate_submit.sh NAME TAG [SCRIPT SUB]   (e.g. ts-overlap-t31-dialog-s20000
# dialog-s20000; SCRIPT default job_t31_gate.sh, SUB default task31-stage1)
set -u
NAME=$1; T=$2; J=${3:-job_t31_gate.sh}; SUB=${4:-task31-stage1}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
S=/workspace/workspace/mingdong/.claude/tmp/claude-1001/-workspace-workspace-mingdong-repo-open-audio-llm/318bdda7-689c-4e40-984e-5390ca3a2d12/scratchpad
FWD=$S/tcp_forward.py; SCO=$S/sco.sh; O=$D/$SUB/gate-$T; LOG=$D/task31-stage1/logs/forward17922.log
mkdir -p $O/logs && chmod 777 $O $O/logs
timeout 180 bash $SCO acp jobs create --workspace-name=workspace-whai --aec2-name=cluster-whai \
  --job-name=${JOB_NAME:-AmphionASR-ts-overlap-t${SUB#task}-gate-$T-capv6-1node} \
  --container-image-url=registry.cn-sh-01.sensecore.cn/ccr-wh/amphion-base:amphion-base-20260923072955 --training-framework=pytorch \
  --worker-spec=N3lS.Ii.I60.94c944g --worker-nodes=1 --priority=NORMAL --quota-type=reserved \
  --storage-mount=01a0c847-3d8d-7b42-8c75-50cbd189bb56:/workspace --command="bash $E/scripts/$J $NAME $T $SUB" 2>&1 \
  | grep -v -i "secret\|access_key" | tail -3
echo "submitted gate $T $(date -u +%FT%TZ)"
until [ -s $O/logs/node-0.txt ]; do sleep 30; done
ip=$(awk '{print $3}' $O/logs/node-0.txt)
( flock 9
  cur=$(pgrep -af "^python3 -I $FWD 17922" | awk '{print $NF}' | head -1)
  allow=${cur:+$cur,}$ip
  pkill -f "^python3 -I $FWD 17922"; sleep 2
  setsid nohup python3 -I $FWD 17922 7890 10.119.18.112 $allow >> $LOG 2>&1 < /dev/null 9>&- &
  sleep 5; pgrep -af "^python3 -I $FWD 17922" | grep -q -- "$allow" && touch $O/wandb-ready && echo "admitted $ip ($allow) $(date -u +%FT%TZ)"
) 9> /dev/shm/fwd17922.lock
