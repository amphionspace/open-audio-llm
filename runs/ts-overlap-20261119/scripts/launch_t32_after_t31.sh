#!/usr/bin/env bash
# tasks/31 -> 32 hand-off on the dev machine, run once stage 1 (pt-3vgbtyn4) has ended with train rc=0 on both nodes:
# 1. export step 30k (audio tower only over 11.17, export_e2e_ckpt.py) and put it in the ae cache as ts-overlap-t31-dialog-s30000;
# 2. build the stage-2 start dir base-t31-dialog-s30000 = a copy of that entry + mtp -> the 11.17 package's mtp/ (cmp-checked;
#    train-t32-stage2.yaml points init_model and export_base at it);
# 3. start the step-30k gate on dev-machine GPUs 0-5 (dev_t31_gate.sh, background);
# 4. submit stage 2 (configs/train-t32-stage2.yaml, 2 nodes) and admit its pods on the W&B forwarder (job_t32_admit.sh);
# 5. submit S2-noctx (configs/train-t32-stage2-noctx.yaml, 1 node: the node d9 freed, held meanwhile by a holder job
#    that is stopped once S2-noctx is queued) and admit it. The two
#    admits run one after the other: each restarts the forwarder with the allow list it read, so in parallel one could
#    drop the other's IPs.
# 6. after each submit, start its 0.25 early check (t32_early_check.sh; it waits for checkpoint-2572 and the dev gate).
# Stage 2 starts before the gate result: the nodes would sit idle for the gate's ~1.5 h otherwise; a failed gate stops it.
# The gate runs on the dev machine so that the 5th ACP node can take S2-noctx (11-29 "没有用上所有节点").
# usage (dev machine, background): launch_t32_after_t31.sh
set -eu; umask 002
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh; PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
BASE1117=/workspace/data/ae-state/model-cache/entries/model-afea989da22b77adc0ce9365
MTP=/workspace/data/packages/amphionasr-1.7b-v3-v18aes-mtp-candidate/model/mtp
CK=$D/task31-stage1/dialog/ckpt/step30000.pt; NAME=ts-overlap-t31-dialog-s30000; B=$D/task32-stage2/base-t31-dialog-s30000
log() { echo "$1 $(date -u +%FT%TZ)"; }
grep -q "train rc=0" $D/task31-stage1/dialog/logs/node-0.txt && grep -q "train rc=0" $D/task31-stage1/dialog/logs/node-1.txt \
  || { log "stage 1 has not ended with rc=0 on both nodes"; exit 2; }
[ -f $CK ] || { log "no $CK"; exit 2; }
OUT=$(bash $AEM stage 2>/dev/null | tail -1); [ -d "$OUT" ] || { log "no stage dir"; exit 2; }
$PY -I $E/scripts/export_e2e_ckpt.py $BASE1117 $CK $OUT thinker.audio_tower.
bash $AEM put --name $NAME $OUT 2>&1 | grep -v -i "secret\|access_key" | tail -2
M=$(bash $AEM fetch $NAME 2>/dev/null | tail -1); [ -f $M/model.safetensors ] || { log "fetch $NAME failed"; exit 2; }
log "exported $NAME = $M"
mkdir -p $B; cp -p $M/* $B/; chmod u+w $B/*; ln -sfn $MTP $B/mtp
cmp $M/model.safetensors $B/model.safetensors
echo "copied from $M (ae cache $NAME) + mtp -> $MTP $(date -u +%FT%TZ)" > $B/SOURCE.txt
log "start dir $B"
bash $E/scripts/dev_t31_gate.sh $NAME dialog-s30000 &
log "gate started on dev GPUs 0-5"
cd /workspace/workspace/mingdong/repo/oal-clean-teacher
SCO=/workspace/workspace/mingdong/.claude/tmp/claude-1001/-workspace-workspace-mingdong-repo-open-audio-llm/318bdda7-689c-4e40-984e-5390ca3a2d12/scratchpad/sco.sh
submit() {  # CONFIG ATTEMPTS_DIR [HOLDER]: launcher submit, stop HOLDER once queued, then admit the pods (blocks until they run)
  PYTHONPATH=$E/shared/code-v5/src timeout 400 $PY -m open_audio_llm.cli train --config $1 2>&1 \
    | grep -v -i "secret\|access_key" | tail -2
  local a=$(ls -d $2/[0-9]* | tail -1)
  grep -q '"execution": "submitted"' $a/status.json || { log "not submitted ($a)"; return 1; }
  if [ -n "${3:-}" ]; then
    timeout 120 bash $SCO acp jobs stop --workspace-name=workspace-whai $3 2>&1 | grep -v -i "secret\|access_key" | tail -1
    log "stopped holder $3"; fi
  bash $E/scripts/job_t32_admit.sh $a; log "admitted $a"; }
K=$D/task32-stage2  # early checks at checkpoint 2572 = round(0.25 x 10290) (README "中途检查"), dev GPU pairs 0/2/4
submit $E/configs/train-t32-stage2.yaml $E/tasks/32-stage2-llm-arabic/attempts || exit 1
bash $E/scripts/t32_early_check.sh $K/checkpoints 2572 ts-overlap-t32-s2-ck2572 t32s2-ck2572 0 2 4 > $K/early-s2.log 2>&1 &
# pt-ku7fwmns: holder on the node d9 freed at 20:38Z (acp_holder.py, 20:40Z), released once S2-noctx is queued
submit $E/configs/train-t32-stage2-noctx.yaml $E/tasks/32-stage2-llm-arabic/attempts-noctx pt-ku7fwmns \
  && bash $E/scripts/t32_early_check.sh $K/checkpoints-noctx 2572 ts-overlap-t32-noctx-ck2572 t32noctx-ck2572 2 4 4 \
       > $K/early-noctx.log 2>&1 &
wait; log "hand-off done"
