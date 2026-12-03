#!/usr/bin/env bash
# tasks/34 (README "第一轮终版结果"): the small delivery suites where round 1's final regressed (chime4, babble4, ctx-v1,
# ts-es-v1) for round 1's mid checkpoints, as one 1-node ACP job: each cached model in NAMES (comma list, at most two) on
# its own four GPUs, the stack of job_t32_d27.sh (shared/pack-mtp-cap, pinned amphion-eval ca7d87f / scoring v6, no
# prediction reuse). Answers whether chime4's "language None" on noisy speech grew through training or swung.
# Tags: ts-overlap-t34-pt-ck4848 -> pt-ck4848-d27s (compare with g3_compare.py against noctxr6-s18947-d27).
# usage: job_t31_gate_submit.sh NAMES T job_t34_d27mid.sh task34-stage3-pt
set -u; umask 000
NAMES=$1; T=$2; SUB=${3:-task34-stage3-pt}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
O=/workspace/data/ts-overlap-20261119/$SUB/gate-$T; L=$O/logs
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
echo "node ip $(hostname -I) $(date -u +%FT%TZ)" > $L/node-0.txt
for _ in $(seq 120); do [ -f $O/wandb-ready ] && break; sleep 20; done
[ -f $O/wandb-ready ] || { echo "no wandb-ready flag $(date -u +%FT%TZ)" >> $L/status.txt; exit 3; }
for N in ${NAMES//,/ }; do
  bash $AEM fetch $N > /dev/null 2>&1 || { echo "$N not cached $(date -u +%FT%TZ)" >> $L/status.txt; exit 3; }
done
export PACK=$E/shared/pack-mtp-cap AE_ENV=/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv NO_REUSE=1
export WB_PROXY=http://10.119.18.112:17922 TEMPLATES=$E/configs/d27-templates
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
cd $E; st start
pids=(); k=0
for N in ${NAMES//,/ }; do
  tag=pt-${N##*-pt-}-d27s
  # GPUs 4k..4k+3, ports 19800+100k (eval_lanes takes PORT_BASE + 10 per lane)
  bash scripts/eval_lanes.sh $N $tag $((4 * k)) $((19800 + 100 * k)) "d27/chime4 d27/babble4" "d27/ctx-v1 d27/ts-es-v1" \
    > $L/eval-$tag.log 2>&1 & pids+=($!); k=$((k + 1))
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
st "d27s rc=$rc"; st done
