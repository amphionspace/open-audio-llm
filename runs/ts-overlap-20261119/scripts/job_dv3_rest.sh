#!/bin/bash
# Re-run single delivery-v3 suites (same env as job_delivery_v3.sh), e.g. after an eval set moved to a new version.
# One lane per model; the run tag T must start with the model's gate tag and a dash (r1205-v3fix), so g3_compare_v3.py
# picks these runs (newest complete run of the tag per eval set). Logs: D/SUB/rest-<T>.log and SUB/status.txt.
# usage: [PACK=DIR] job_dv3_rest.sh SUB "NAME T gpu port suites|NAME T gpu port suites"
set -u; umask 000
SUB=$1; LANES=$2
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
L=$D/$SUB; mkdir -p $L
export PACK=${PACK:-$E/shared/pack-mtp-cap} AE_ENV=$D/ae-84a4540-venv NO_REUSE=1 WB_PROXY=http://10.119.18.112:17922
export TEMPLATES=$E/configs/delivery-v3 CATALOG=$D/delivery-v3-catalog
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
cd $E; st "start [$LANES]"
IFS='|' read -ra LS <<< "$LANES"
# the tag must extend a gate run's tag (r1205 -> r1205-v3fix), or g3_compare_v3.py would not find these runs
for l in "${LS[@]}"; do read -r _ t _ <<< "$l"; [ "${t%%-*}" != "$t" ] && [ -d $D/delivery-v3/gate-${t%%-*}-dv3 ] \
  || { st "refused: $t does not extend a delivery-v3 gate tag"; exit 4; }; done
for l in "${LS[@]}"; do read -r name t gpu port suites <<< "$l"
  ( bash scripts/eval_lanes.sh $name $t $gpu $port "$suites" > $L/rest-$t.log 2>&1; st "$t rc=$?" ) &
done; wait; st done
