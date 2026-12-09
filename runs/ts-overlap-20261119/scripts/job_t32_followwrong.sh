#!/usr/bin/env bash
# tasks/32 AF-435 item 1 white-box (12-07), ACP 1 node: followwrong_score.py on 11.17's first-other target-present
# windows for 11.17, task 29 step 10k (worst wrong-speaker), encreplay001 step 30k (mildest), task 31 step 30k (stage 1
# end) and round 7 (12.05). 16 shards, two per GPU; each model's own first-other run is the HF/served check.
# usage: job_t32_followwrong.sh [OUT_DIR MODEL ...]   (default: the 12-07 run, outputs and logs in
#   /workspace/data/ts-overlap-20261119/task32-stage2/followwrong-1207; tasks/38 passes its own dir and model)
set -u; umask 000
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; O=${1:-/workspace/data/ts-overlap-20261119/task32-stage2/followwrong-1207}; [ $# -gt 0 ] && shift
B=/workspace/data/ae-runs; M=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python; C7=$E/shared/code-v7
REF=$B/whitebox-merge-v18a-es116inc/runs/run-20261204T091248Z-9a2df79a
export PYTHONPATH=$C7/src:$C7/audio-data-contract-src AUDIO_DATA_ROOTS_FILE=/workspace/data/registry/roots.json HF_HUB_OFFLINE=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $O/logs; echo "node $(hostname -I) $(date -u +%FT%TZ)" > $O/logs/node.txt
st() { echo "$1 $(date -u +%FT%TZ)" >> $O/status.txt; }
own_run() {  # the model's own first-other run
  for r in $(ls -d $B/$1/runs/run-* 2>/dev/null); do grep -q 'ts-asr-first-other' $r/run.json 2>/dev/null && [ -s $r/predictions.jsonl ] && echo $r; done | tail -1
}
st start; rc=0
MODELS=${*:-whitebox-merge-v18a-es116inc ts-overlap-t29simnegasr-s10000 ts-overlap-encreplay001-s30000 ts-overlap-t31-dialog-s30000 ts-overlap-t32-noctxr7-s19332}
for m in $MODELS; do
  ck=$(bash $M fetch $m | tail -1); [ -f "$ck/model.safetensors" ] || { st "$m fetch failed"; rc=1; continue; }
  own=$(own_run $m); mkdir -p $O/$m; st "$m start own=$own"
  pids=()
  for s in $(seq 0 15); do
    CUDA_VISIBLE_DEVICES=$((s % 8)) $PY $E/scripts/followwrong_score.py --checkpoint $ck --run-dir $REF --own-run "$own" --own 30 \
      --out $O/$m/shard-$s.jsonl --shard $s --num-shards 16 --workers 3 > $O/logs/$m-$s.log 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  st "$m done rc=$rc $(cat $O/$m/shard-*.jsonl | wc -l) samples"
done
st "done rc=$rc"; exit $rc
