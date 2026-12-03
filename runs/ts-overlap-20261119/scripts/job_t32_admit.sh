#!/usr/bin/env bash
# tasks/32: admit the pods of a launcher-submitted ACP attempt on this dev machine's W&B forwarder 10.119.18.112:17922
# (-> local proxy 7890), keeping the IPs already admitted. The launcher's job has no wandb-ready wait (its rank 0 starts the
# W&B recorder at once and fails after tracking.startup_timeout), so this polls `sco acp jobs get-workers` for the pod IPs
# (the POD_IP column = the node's `hostname -I`, checked on pt-jzi0k9sj) and restarts the forwarder as soon as all pods have one.
# usage (dev machine, background, right after `open_audio_llm.cli train` printed the job): job_t32_admit.sh ATTEMPT_DIR
set -u
A=$1; S=/workspace/workspace/mingdong/.claude/tmp/claude-1001/-workspace-workspace-mingdong-repo-open-audio-llm/318bdda7-689c-4e40-984e-5390ca3a2d12/scratchpad
FWD=$S/tcp_forward.py; SCO=$S/sco.sh; LOG=/workspace/data/ts-overlap-20261119/task31-stage1/logs/forward17922.log
job=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['cluster']['job'])" $A/status.json) || exit 2
n=$(python3 -c "import yaml,sys;print(yaml.safe_load(open(sys.argv[1]))['cluster']['nodes'])" $A/effective.yaml) || exit 2
while :; do
  ips=$(timeout 60 bash $SCO acp jobs get-workers --workspace-name=workspace-whai $job 2>/dev/null \
        | awk -F'|' '$2 ~ /pt-/ && $6 ~ /Running/ {gsub(/ /, "", $5); print $5}' | grep -E '^[0-9.]+$' | sort -u)
  [ $(echo "$ips" | grep -c .) -ge $n ] && break; sleep 10
done
# under the same tmpfs lock as job_t31_gate_submit.sh, so a gate admission at the same moment keeps this one's IPs
( flock 9
  cur=$(pgrep -af "^python3 -I $FWD 17922" | awk '{print $NF}' | head -1); allow=$cur
  for ip in $ips; do echo ",$allow," | grep -q ",$ip," || allow=${allow:+$allow,}$ip; done
  pkill -f "^python3 -I $FWD 17922"; sleep 2
  setsid nohup python3 -I $FWD 17922 7890 10.119.18.112 $allow >> $LOG 2>&1 < /dev/null 9>&- &
  sleep 5; pgrep -af "^python3 -I $FWD 17922" | grep -q -- "$allow" && echo "admitted $(echo $ips) for $job ($allow) $(date -u +%FT%TZ)"
) 9> /dev/shm/fwd17922.lock
