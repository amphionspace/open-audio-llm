#!/usr/bin/env bash
# Upload the evaluation runs a node could not upload (eval_lanes.sh lists them as "pending" in LOGDIR/wandb-sync.txt), from
# the dev machine through its local proxy 7890. W&B is only a record: evaluations never wait for it (user, 12-04).
# usage: wandb_backfill.sh LOGDIR   (LOGDIR = configs/eval-TAG/logs; appends "synced DIR" lines, so a rerun skips them)
set -u
L=$1; PY=/workspace/workspace/mingdong/miniconda3/envs/amphion-eval/bin/python
source /workspace/workspace/mingdong/.config/open-audio-llm/wandb-cluster.sh >/dev/null 2>&1
unset no_proxy NO_PROXY; export WANDB_HTTP_PROXY=http://127.0.0.1:7890 WANDB_HTTPS_PROXY=http://127.0.0.1:7890
for d in $(awk '$1 == "pending" {print $2}' $L/wandb-sync.txt | sort -u); do
  grep -qx "synced $d" $L/wandb-sync.txt && continue
  timeout 600 $PY -m wandb sync "$d" > /dev/null 2>&1 && echo "synced $d" || echo "still pending $d"
done | tee -a $L/wandb-sync.txt | awk '{n[$1 == "synced" ? "synced" : "still-pending"]++} END {for (k in n) print k, n[k]}'
