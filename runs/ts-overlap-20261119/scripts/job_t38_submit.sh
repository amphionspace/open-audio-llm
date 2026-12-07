#!/usr/bin/env bash
# tasks/38: submit job_t38_train.sh as an ACP job (pair: 2 nodes, 30k steps; smoke: 1 node, 60 steps, one save), then admit
# node 0 on this dev machine's W&B forwarder 10.119.18.112:17922 (-> local proxy 7890), keeping the IPs already admitted,
# and raise wandb-ready. Training waits at most 3 min for it (WANDB_READY_WAIT 18), then logs offline.
# Run through task37-round9/plainenv.sh (this agent session's BASH_ENV breaks SenseCore calls).
# usage (dev machine, background): job_t38_submit.sh pair|smoke
set -u
ARM=$1; E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
S=/workspace/workspace/mingdong/.claude/tmp/claude-1001/-workspace-workspace-mingdong-repo-open-audio-llm/318bdda7-689c-4e40-984e-5390ca3a2d12/scratchpad
FWD=$S/tcp_forward.py; SCO=$S/sco.sh; O=$D/task38-stage1-paired/$ARM; LOG=$D/task31-stage1/logs/forward17922.log
case $ARM in
  pair) NAME=AmphionASR-ts-overlap-t38-stage1-pairsim05-pairmeet05-dialog-v4text-firstenroll08-30k; NODES=2; ENVS="" ;;
  smoke) NAME=AmphionASR-ts-overlap-t38-stage1-pairsim05-pairmeet05-smoke60-1node; NODES=1; ENVS="STEPS=60 SAVE_EVERY=60" ;;
  *) echo "unknown ARM $ARM"; exit 2 ;;
esac
mkdir -p $O/logs && chmod 777 $O $O/logs
timeout 180 bash $SCO acp jobs create --workspace-name=workspace-whai --aec2-name=cluster-whai --job-name=$NAME \
  --container-image-url=registry.cn-sh-01.sensecore.cn/ccr-wh/amphion-base:amphion-base-20260923072955 --training-framework=pytorch \
  --worker-spec=N3lS.Ii.I60.94c944g --worker-nodes=$NODES --priority=NORMAL --quota-type=reserved \
  --storage-mount=01a0c847-3d8d-7b42-8c75-50cbd189bb56:/workspace \
  --command="env WANDB_READY_WAIT=18 $ENVS bash $E/scripts/job_t38_train.sh $O t38-$ARM pair" 2>&1 \
  | grep -v -i "secret\|access_key" | tail -3
echo "submitted $NAME $(date -u +%FT%TZ)"
until [ -s $O/logs/node-0.txt ]; do sleep 30; done
ip=$(awk '{print $6}' $O/logs/node-0.txt); cur=$(pgrep -af "^python3 -I $FWD 17922" | awk '{print $NF}' | head -1)
allow=${cur:+$cur,}$ip
pkill -f "^python3 -I $FWD 17922"; sleep 2
setsid nohup python3 -I $FWD 17922 7890 10.119.18.112 $allow >> $LOG 2>&1 < /dev/null &
sleep 5; pgrep -af "^python3 -I $FWD 17922" | grep -q -- "$allow" && touch $O/wandb-ready && echo "admitted $ip $(date -u +%FT%TZ)"
