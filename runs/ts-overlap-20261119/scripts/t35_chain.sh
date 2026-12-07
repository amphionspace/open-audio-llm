#!/usr/bin/env bash
# tasks/35: wait for ts_nonspeech_pool@events-fsd50k-20261205 in the registry (amphiondata-8e registers it), then write
# the configs (make_t35_configs.py), run the CPU data preflight (job_t32_preflight.sh t35) and, if all three streams pass,
# start both arms' launchers detached (launch_t35.sh fix / pt). Exits after starting them or on the first failure.
# usage (dev machine, background): t35_chain.sh   (log: task35-round8/chain.log)
set -u; umask 002
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; K=/workspace/data/ts-overlap-20261119/task35-round8
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
log() { echo "$1 $(date -u +%FT%TZ)"; }
until grep -q 'version: events-fsd50k-20261205' /workspace/data/registry/catalog/ts_nonspeech_pool.yaml 2>/dev/null \
  && [ -f /workspace/data/datasets/ts_nonspeech_pool/versions/events-fsd50k-20261205/record_index/index.json ]; do sleep 60; done
log "registered"
cd $E/scripts && $PY -I make_t35_configs.py > $K/make-configs.log 2>&1 || { log "make_t35_configs failed"; exit 1; }
tail -4 $K/make-configs.log
rm -f $K/preflight/status.txt
bash $E/scripts/job_t32_preflight.sh t35
cat $K/preflight/status.txt
for PF in t35-ce-fix t35-ce-pt t35-replay-pt; do
  grep -q "^$PF rc=0" $K/preflight/status.txt || { log "$PF preflight failed"; exit 2; }
done
log "preflights passed"
for ARM in fix pt; do
  setsid nohup bash $E/scripts/launch_t35.sh $ARM > $K/launch-$ARM.log 2>&1 < /dev/null &
done
log "launchers started"
