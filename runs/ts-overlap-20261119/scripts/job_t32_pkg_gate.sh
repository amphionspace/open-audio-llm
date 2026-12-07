#!/usr/bin/env bash
# tasks/32 (12-05), ACP 1 node: the 12.05 delivery package served by its own serve.sh with the optional confidence gate
# turned on (AMPHION_CONFIDENCE_GATE=on, threshold = serve.sh default -1.50; MTP k=2 and output cap as shipped), on every
# suite that goes through the plain ASR server; compared afterwards with the gate-off runs of round 7. One GPU per lane
# (ASR_ONLY); asr-benchmark in 4 parts and hotword-bench sampled (configs/gate-templates, make_pkg_gate_templates.py).
# usage: job_t32_pkg_gate.sh PKG_DIR TAG [SUB]
set -u; umask 000
N=$1; T=$2; SUB=${3:-task32-stage2}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
L=/workspace/data/ts-overlap-20261119/$SUB/gate-$T/logs
echo "node ip $(hostname -I) $(date -u +%FT%TZ)" > $L/node-0.txt
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
export PACK=$N MODEL_DIR=$N/model LANE_MTP_TOKENS=2 ASR_ONLY=1 AMPHION_CONFIDENCE_GATE=on NO_REUSE=1
export TEMPLATES=$E/configs/gate-templates WB_PROXY=http://10.119.18.112:17922 AE_ENV=/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv
cd $E; st start
bash scripts/eval_lanes.sh amphionasr-ar-r7-pkg-gate $T 0 19800 "g/asrb-p1" "g/asrb-p2" "g/asrb-p3" "g/asrb-p4" "g/hwb-s1500" \
  "d27/es-asr d27/hotword-bench-es d27/babble-es" \
  "d27/chime4 d27/babble3 d27/babble4 d27/customer-asr d27/customer-hotwords d27/police d27/police-single d27/scene-asr" \
  "ar/arasr ar/arbab ar/arhw" > $L/eval.log 2>&1
st "evals rc=$?"
C=$E/configs/eval-$T/logs
echo "gate on in $(grep -l 'ASR confidence gate on' $C/serve-asr-*.log | wc -l) of $(ls $C/serve-asr-*.log | wc -l) ASR servers; rejected $(cat $C/serve-asr-*.log | grep -c 'ASR output rejected')" >> $L/status.txt
st done
