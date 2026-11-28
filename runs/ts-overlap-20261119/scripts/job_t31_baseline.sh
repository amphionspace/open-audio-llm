#!/usr/bin/env bash
# tasks/31 baseline on the stage-1 gate stack, dev machine: 11.17 served by shared/pack-mtp-cap (output cap), scored by the
# pinned amphion-eval ca7d87f (scoring v6, AE_ENV), prediction reuse off (NO_REUSE: the inference identity does not see
# the cap). Suites: the task 29 gate (v12, English TS, plain ASR, customer TS), Spanish plain ASR and TS (11.17's
# delivery suite eval-v18a-es116inc), scene-asr, and the four meeting suites. Then task 29 step 30k on the two Spanish
# suites (never measured on Spanish). GPUs 0-1 asrfull then the step-30k Spanish lane, 6-7 the rest of the core and
# scene-asr, 2-5 the meetings once the output-cap check (job_t31_capcheck.sh and its step-30k rerun without reuse) has
# released them.
# Models must already be in the local cache (unsetting no_proxy breaks the COS fetch).  usage: job_t31_baseline.sh
set -u; umask 000
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
L=/workspace/data/ts-overlap-20261119/task31-stage1/logs; mkdir -p $L; cd $E; unset no_proxy NO_PROXY
G=/workspace/workspace/mingdong/repo/oal-grpo/runs/amphionasr2-grpo-20261101/configs
R=whitebox-merge-v18a-es116inc; T=r1117-capv6
export PACK=$E/shared/pack-mtp-cap AE_ENV=/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv NO_REUSE=1 WB_PROXY=http://127.0.0.1:7890
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/eval-baseline.txt; }
st start
( TEMPLATES=$G bash scripts/eval_lanes.sh $R $T-asrfull 0 19700 "eval-v18avg3-ckpt400-asrfull/asrfull" > $L/eval-$T-asrfull.log 2>&1; st "$T asrfull rc=$?"
  TEMPLATES=$G bash scripts/eval_lanes.sh ts-overlap-t29simnegasr-s30000 s30k-capv6-es 0 19710 "eval-v18a-es116inc/esasr eval-v18a-es116inc/tses" \
    > $L/eval-s30k-capv6-es.log 2>&1; st "s30k es rc=$?" ) &
( TEMPLATES=$G bash scripts/eval_lanes.sh $R $T-core 6 19720 \
    "eval-sumfull-es116-core/v12 eval-sumfull-es116-core/tsen eval-sumfull-es116-core/custts eval-v18a-es116inc/esasr eval-v18a-es116inc/tses" \
    > $L/eval-$T-core.log 2>&1; st "$T core rc=$?"
  TEMPLATES=$E/configs bash scripts/eval_lanes.sh $R $T-scene 6 19730 "eval-cand-soup/scene-asr-asronly-data" > $L/eval-$T-scene.log 2>&1; st "$T scene rc=$?" ) &
( until grep -q "^done" $L/eval-capcheck.txt 2>/dev/null && grep -q "^s30k-2 rc=" $L/eval-capcheck.txt; do sleep 60; done
  TEMPLATES=$E/configs/meeting-bench CATALOG=/workspace/data/registry/catalog bash scripts/eval_lanes.sh $R $T-meeting 2 19740 \
    "meeting/a4ramc meeting/alibase" "meeting/alinear meeting/alisnr" > $L/eval-$T-meeting.log 2>&1; st "$T meeting rc=$?" ) &
wait; st done
