#!/usr/bin/env bash
# tasks/41 中途早检 (README "完成条件"): once the arm's first saved checkpoint (save_fractions 0.25) is in place, put its
# regular files in the ae cache as ts-overlap-t41-ARM-ckSTEP and submit the turn-taking checks as a 4-GPU ACP job
# (job_t41_early.sh; the dev-machine GPUs are shared with other sessions and a server there can lose its memory).
# usage (dev machine, background): t41_early_check.sh ARM   (status: D/task41-round11/early/ARM-status.txt)
set -u; umask 002
ARM=$1
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh
R=$D/task41-round11/$ARM/checkpoints; O=$D/task41-round11/early; mkdir -p $O
st() { echo "$1 $(date -u +%FT%TZ)" >> $O/$ARM-status.txt; }
st "waiting for the first checkpoint in $R"
until C=$(ls -d $R/checkpoint-* 2>/dev/null | sort -t- -k2 -n | head -1) && [ -f "$C/model.safetensors" ]; do sleep 120; done
S=${C##*-}; NAME=ts-overlap-t41-$ARM-ck$S; st "found $C"
if ! bash $AEM fetch $NAME > /dev/null 2>&1; then
  OUT=$(bash $AEM stage 2>/dev/null | tail -1); [ -d "$OUT" ] || { st "no stage dir"; exit 2; }
  for f in $C/*; do [ -f "$f" ] && [ ! -L "$f" ] && cp -p "$f" $OUT/; done
  cmp $C/model.safetensors $OUT/model.safetensors || { st "copy differs"; exit 2; }
  bash $AEM put --name $NAME $OUT 2>&1 | grep -v -i "secret\|access_key" | tail -2 >> $O/$ARM-status.txt
  bash $AEM fetch $NAME > /dev/null 2>&1 || { st "fetch $NAME failed"; exit 2; }
fi
st "cached $NAME"
bash $E/scripts/job_t41_early_submit.sh $NAME $ARM-ck$S >> $O/$ARM-status.txt 2>&1
st "submitted (results: early/$ARM-ck$S-*)"
