#!/usr/bin/env bash
# tasks/32: build the record indexes of the stage-2 data configs and run the loader's data preflight at 16 ranks,
# outside the trainer (same reason as job_t31_preflight.sh: index building uses a spawn pool, and spawned children
# re-run an unguarded training script's top level). Code = shared/code-v5.
# usage: job_t32_preflight.sh [ctxkl|lid|allspk|asrce|r5|r6|formal]   (CPU only)
#   ctxkl (default): CE + replay streams of scripts/ctx_kl_train.py, batch 1 as the ctx run's preflight
#   lid: the second round's CE streams (yodas_ar / masc re-filtered by language; the replay stream is unchanged)
#   formal: the superseded formal-trainer config, batch 6
#   allspk: the third round's CE streams (lid + allspk-asr under CE, make_t32_allspk_configs.py)
#   asrce: the fourth round's CE streams (allspk + 11.17's plain-ASR block under CE, make_t32_asrce_configs.py)
#   r5: the fifth round's CE streams and replay stream (Arabic transcription x2, wenetspeech_clean final v6;
#       make_t32_r5_configs.py)
#   r6: the sixth round's CE streams (English plain-ASR rows x2, make_t32_r6_configs.py; the replay stream is round 5's)
#   t34pt: tasks/34 (stage 3, Portuguese) CE and replay streams (make_t34_pt_configs.py), reports in task34-stage3-pt/preflight
#   t35: tasks/35 arms fix (CE) and pt (CE + replay) (make_t35_configs.py), code-v7 (hotword_negative), reports in task35-round8/preflight
#   t39: tasks/39 arms b4796 / b823 (CE; replay = t35's pt) (make_t39_configs.py), code-v7, reports in task39-round10/preflight
#   t37: tasks/37 arms n6k / n3k (CE; replay = t35's pt, already passed) (make_t37_configs.py), code-v7, reports in task37-round9/preflight
set -u
MODE=${1:-ctxkl}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
O=/workspace/data/ts-overlap-20261119/task32-stage2/preflight
[ "$MODE" = t34pt ] && O=/workspace/data/ts-overlap-20261119/task34-stage3-pt/preflight
CODE=code-v5; [ "$MODE" = t35 ] && O=/workspace/data/ts-overlap-20261119/task35-round8/preflight && CODE=code-v7
[ "$MODE" = t37 ] && O=/workspace/data/ts-overlap-20261119/task37-round9/preflight && CODE=code-v7
[ "$MODE" = t39 ] && O=/workspace/data/ts-overlap-20261119/task39-round10/preflight && CODE=code-v7
mkdir -p $O
export PYTHONPATH=$E/shared/$CODE/src:$E/shared/$CODE/audio-data-contract-src AUDIO_DATA_ROOTS_FILE=/workspace/data/registry/roots.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python
run() {  # name data-config batch-size
  $PY -m open_audio_llm.data.catalog_cache --data_config $2 --workers 24 --level-samples 0 \
      --world-size 16 --batch-size $3 --preflight-report $O/data-preflight-$1.json > $O/preflight-$1.log 2>&1
  echo "$1 rc=$? $(date -u +%FT%TZ)" >> $O/status.txt
}
case $MODE in
  ctxkl) run t32-ce $E/configs/t32-ce-data.yaml 1; run t32-replay $E/configs/t32-replay-data.yaml 1 ;;
  lid) run t32-ce-lid $E/configs/t32-ce-data-lid.yaml 1; run t32-ce-noctx-lid $E/configs/t32-ce-data-noctx-lid.yaml 1 ;;
  asrce) run t32-ce-asrce $E/configs/t32-ce-data-asrce.yaml 1; run t32-ce-noctx-asrce $E/configs/t32-ce-data-noctx-asrce.yaml 1 ;;
  allspk) run t32-ce-allspk $E/configs/t32-ce-data-allspk.yaml 1; run t32-ce-noctx-allspk $E/configs/t32-ce-data-noctx-allspk.yaml 1 ;;
  r5) run t32-ce-r5 $E/configs/t32-ce-data-r5.yaml 1; run t32-ce-noctx-r5 $E/configs/t32-ce-data-noctx-r5.yaml 1
      run t32-replay-r5 $E/configs/t32-replay-data-r5.yaml 1 ;;
  r6) run t32-ce-r6 $E/configs/t32-ce-data-r6.yaml 1; run t32-ce-noctx-r6 $E/configs/t32-ce-data-noctx-r6.yaml 1 ;;
  t34pt) run t34-ce-pt $E/configs/t34-ce-data-pt.yaml 1; run t34-replay-pt $E/configs/t34-replay-data-pt.yaml 1 ;;
  t35) run t35-ce-fix $E/configs/t35-ce-data-fix.yaml 1; run t35-ce-pt $E/configs/t35-ce-data-pt.yaml 1
       run t35-replay-pt $E/configs/t35-replay-data-pt.yaml 1 ;;
  t39) run t39-ce-b4796 $E/configs/t39-ce-data-b4796.yaml 1; run t39-ce-b823 $E/configs/t39-ce-data-b823.yaml 1 ;;
  t37) run t37-ce-n6k $E/configs/t37-ce-data-n6k.yaml 1; run t37-ce-n3k $E/configs/t37-ce-data-n3k.yaml 1 ;;
  formal) run t32-stage2 $E/configs/train-data-t32-stage2.yaml 6 ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
