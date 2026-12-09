#!/usr/bin/env bash
# tasks/38 final gate (README "完成条件"), dev machine, background; nothing here waits on me being online:
# 1. export steps 10k/20k/30k (audio tower only over 11.17, export_e2e_ckpt.py, as launch_t32_after_t31.sh) into the ae cache
#    as ts-overlap-t38-pair-s<STEP>;
# 2. step 30k: delivery suite v2 (job_dv2_submit.sh: task 31 gates, pair, d27 incl. ctx-v1 / first-other, Arabic, Portuguese, v17);
# 3. once that job's status says done: the enrollment-dependence white-box (job_t32_followwrong.sh on the model's own
#    first-other run), 1 ACP node.
# usage: launch_t38_gate.sh   (log: task38-stage1-paired/gate-launch.log)
set -u; umask 002
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; D=/workspace/data/ts-overlap-20261119; K=$D/task38-stage1-paired
AEM=/workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh; PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
BASE1117=/workspace/data/ae-state/model-cache/entries/model-afea989da22b77adc0ce9365
P=$D/task37-round9/plainenv.sh; SCO=$(grep -oE '^SCO=[^ ]+' $E/scripts/job_dv2_submit.sh | cut -d= -f2)
L=$K/gate-launch.log; log() { echo "$1 $(date -u +%FT%TZ)" >> $L; }
for s in 30000 20000 10000; do
  N=ts-overlap-t38-pair-s$s
  if ! bash $AEM fetch $N > /dev/null 2>&1; then
    OUT=$(bash $AEM stage 2>/dev/null | tail -1); [ -d "$OUT" ] || { log "no stage dir"; exit 2; }
    $PY -I $E/scripts/export_e2e_ckpt.py $BASE1117 $K/pair/ckpt/step$s.pt $OUT thinker.audio_tower. >> $L 2>&1 || { log "export $s failed"; exit 2; }
    bash $AEM put --name $N $OUT 2>&1 | grep -v -i "secret\|access_key" | tail -1 >> $L
  fi
  bash $AEM fetch $N > /dev/null 2>&1 && log "cached $N" || { log "fetch $N failed"; exit 2; }
  [ $s = 30000 ] && bash $P bash $E/scripts/job_dv2_submit.sh $N t38s30k task38-stage1-paired >> $L 2>&1
done
ST=$K/gate-t38s30k-dv2/logs/status.txt
until grep -q '^done' $ST 2>/dev/null; do sleep 300; done
log "dv2 done; submit followwrong"
O=$K/followwrong; mkdir -p $O && chmod 777 $O
timeout 180 bash $P bash $SCO acp jobs create --workspace-name=workspace-whai --aec2-name=cluster-whai --job-name=AmphionASR-ts-overlap-t38-followwrong \
  --container-image-url=registry.cn-sh-01.sensecore.cn/ccr-wh/amphion-base:amphion-base-20260923072955 --training-framework=pytorch \
  --worker-spec=N3lS.Ii.I60.94c944g --worker-nodes=1 --priority=NORMAL --quota-type=reserved \
  --storage-mount=01a0c847-3d8d-7b42-8c75-50cbd189bb56:/workspace \
  --command="bash $E/scripts/job_t32_followwrong.sh $O ts-overlap-t38-pair-s30000" 2>&1 | grep -v -i "secret\|access_key" | tail -2 >> $L
log done
