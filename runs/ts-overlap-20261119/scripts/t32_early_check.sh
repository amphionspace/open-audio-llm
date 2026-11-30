#!/usr/bin/env bash
# tasks/32 中途检查 (README "完成条件", pre-registered): once CKPT_ROOT/checkpoint-STEP exists (export() renames the
# finished dir into place), put its files in the ae cache as NAME and run the check's suites on dev-machine GPU pairs on
# the 11.17 gate's stack (pack-mtp-cap, pinned amphion-eval ca7d87f / scoring v6, no prediction reuse):
#   GA: asrfull (Chinese / English plain ASR; zh / en tags via lang_tag_report.py) | GC: v12 + tsen | GR: ar-asr-test
#   (GC = GR: v12 + tsen, then ar-asr-test on that pair). Each lane waits until its GPUs are free.
# Only the regular files are cached: eval_lanes serves without MTP (11.17's cache entry has no mtp/ either), and put
# moves a directory built in an `ae models stage` dir.
# usage (dev machine, background): t32_early_check.sh CKPT_ROOT STEP NAME TAG GA GC GR   (GA - : no asrfull lane)
set -u; umask 002
R=$1; S=$2; NAME=$3; T=$4; GA=$5; GC=$6; GR=$7
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
G=/workspace/workspace/mingdong/repo/oal-grpo/runs/amphionasr2-grpo-20261101/configs
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
C=$R/checkpoint-$S; O=/workspace/data/ts-overlap-20261119/task32-stage2/early-$T; L=$O/logs; mkdir -p $L
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
st "waiting for $C"
until [ -f $C/model.safetensors ]; do sleep 60; done
st "found $C"
# a rerun (a lane failed) finds NAME already cached and does not stage a second copy
if ! bash $AEM fetch $NAME > /dev/null 2>&1; then
  OUT=$(bash $AEM stage 2>/dev/null | tail -1); [ -d "$OUT" ] || { st "no stage dir"; exit 2; }
  for f in $C/*; do [ -f "$f" ] && [ ! -L "$f" ] && cp -p "$f" $OUT/; done
  cmp $C/model.safetensors $OUT/model.safetensors || { st "copy differs"; exit 2; }
  bash $AEM put --name $NAME $OUT 2>&1 | grep -v -i "secret\|access_key" | tail -2 >> $L/status.txt
  bash $AEM fetch $NAME > /dev/null 2>&1 || { st "fetch $NAME failed"; exit 2; }
fi
st "cached $NAME"
export PACK=$E/shared/pack-mtp-cap AE_ENV=/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv NO_REUSE=1
export WB_PROXY=http://127.0.0.1:7890
# The dev step-30k gate (dev_t31_gate.sh) runs several eval_lanes calls one after another on a pair, which is free for
# a few seconds in between; so wait for it to finish, and take a pair only after it has stayed free for 90 s.
GATE=/workspace/data/ts-overlap-20261119/task31-stage1/gate-dialog-s30000/logs/status.txt
until [ ! -f $GATE ] || grep -q "^done" $GATE; do sleep 60; done
idle() { [ $(nvidia-smi -i $1,$(($1 + 1)) --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l) = 0 ]; }
free() { local n=0; while [ $n -lt 3 ]; do if idle $1; then n=$((n + 1)); else n=0; fi; sleep 45; done; }
# lane PAIR TEMPLATES TAG PORT SUITES: one eval_lanes call on GPUs PAIR, PAIR+1 under that pair's lock, so the S2 and
# S2-noctx checks (both run from this script) never start servers on the same pair at once.
# The locks live on local tmpfs: on 11-29 23:45 both checks got the flock on the same /workspace (quarkfs, FUSE) file
# and started servers on GPUs 2-3 with the same ports (the same test blocks at other times).
LK=/dev/shm/t32-gpu-locks; mkdir -p $LK
lane() { local g=$1 tp=$2 t=$3 pb=$4; shift 4
  ( flock 9; free $g; TEMPLATES=$tp bash scripts/eval_lanes.sh $NAME $T-$t $g $pb "$@" > $L/eval-$t.log 2>&1
    st "$t rc=$?" ) 9> $LK/gpu$g.lock; }
asrfull() { lane $GA $G asrfull $((19900 + 10 * GA)) "eval-v18avg3-ckpt400-asrfull/asrfull"; }
core() { lane $GC $G core $((19900 + 10 * GC)) "eval-sumfull-es116-core/v12 eval-sumfull-es116-core/tsen"; }
ar() { lane $GR $E/configs/ar-templates ar $((19905 + 10 * GR)) "ar/arasr"; }
cd $E
[ $GA = - ] || asrfull &
if [ $GC = $GR ]; then (core; ar) & else core & ar & fi
wait; st done
