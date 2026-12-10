#!/usr/bin/env bash
# Evaluate one cached model on 11.17's suites, each lane = one ASR + one TS server on two GPUs (pack-mtp/serve.sh, no MTP,
# the stack of the 11.17 gate runs). Configs are written to configs/eval-TAG/ from the 11.17-era templates.
# LANE_MTP_TOKENS=k turns MTP on (a package self-check); the gates run without it.
# ASR_ONLY=1: suites that only use the plain ASR server; each lane then takes one GPU and starts no TS server.
# Usage: [SERVE_PY=python] [LANE_GPU_UTIL=f] [ONE_GPU=1] [TS_ONLY=1] [PACK=DIR] [MODEL_DIR=DIR] [LANE_MTP_TOKENS=k] [ASR_ONLY=1] [TEMPLATES=DIR] [CATALOG=DIR] [ROOTS=FILE] [AE_ENV=DIR] [NO_REUSE=1] eval_lanes.sh CACHE_NAME TAG GPU_BASE PORT_BASE "LANE1 suites" ...
# (suite = <template dir>/<name>; TEMPLATES holds the template dirs, CATALOG is the data catalog, default the registry;
# AE_ENV = a venv made with --system-site-packages on the shared amphion-eval env plus a pinned amphion-eval, for eval
# sets and scoring newer than that env, e.g. the Arabic sets. Not PYTHONPATH: after-training drops it when it starts the
# evaluator, which then scores with the shared env's version.)
# NO_REUSE=1 writes `reuse: false`: amphion-eval >= 0.15 otherwise takes predictions of earlier runs of the same weights
# and options, and its inference identity does not see a runtime change such as the output cap of shared/pack-mtp-cap.
set -u; umask 000
NAME=$1; T=$2; GB=$3; PB=$4; shift 4
ENVS=/workspace/workspace/mingdong/miniconda3/envs; PY=${SERVE_PY:-$ENVS/vllm-serving/bin/python}  # SERVE_PY: e.g. vllm-serving-032 for a vLLM 0.32 package
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
# MODEL_DIR serves a model directory as it is (a delivery package's model/) instead of the ae cache entry of NAME.
M=${MODEL_DIR:-$(bash /workspace/workspace/mingdong/scratch/acp-dev/ae-models.sh fetch $NAME)} || { echo "fetch $NAME failed"; exit 2; }
# PACK picks the serving runtime; the looped encoder (tasks/11) needs shared/pack-loop, the old runtime skips its weights.
P=${PACK:-/workspace/workspace/mingdong/repo/oal-joint-mtp/runs/joint-mtp-spec-20261107/shared/pack-mtp}
G=${TEMPLATES:-/workspace/workspace/mingdong/repo/oal-grpo/runs/amphionasr2-grpo-20261101/configs}
O=$E/configs/eval-$T; L=$O/logs; mkdir -p $L
OUT=/workspace/data/ae-runs/$NAME
python3 - "$M" "$NAME" > $O/handoff.json <<'PY'
import json, sys
print(json.dumps({"framework": "open-audio-llm", "schema_version": 2, "checkpoint": sys.argv[1], "base_model": "", "tuner_type": "full",
                  "selection": "final", "global_step": 0, "training_run": sys.argv[2]}))
PY
mk() { local src=$1 s=$2 pa=$3 pt=$4 tn=$T-tsasr-$4
  [ "${ASR_ONLY:-0}" = 1 ] && { pt=$pa; tn=$T-asr-$pa; }
  sed -E -e "s#^model_name: .*#model_name: $NAME#" -e "s#^output_root: .*#output_root: $OUT#" \
      -e "s#^server_url: .*#server_url: http://127.0.0.1:$pa#" -e "s#^served_model: .*#served_model: $T-asr-$pa#" \
      -e "s#^tsasr_server_url: .*#tsasr_server_url: http://127.0.0.1:$pt#" -e "s#^tsasr_served_model: .*#tsasr_served_model: $tn#" \
      $G/$src/after-training-$s.yaml > $O/after-training-$s.yaml
  [ "${NO_REUSE:-0}" = 1 ] && echo "reuse: false" >> $O/after-training-$s.yaml
  # stale-template check on the template's own fields; the lines rewritten above carry this run's NAME/TAG, which
  # may legitimately contain these strings (e.g. evaluating the v18avg3 model itself)
  grep -v -E "^\s*#|^(model_name|output_root|server_url|served_model|tsasr_server_url|tsasr_served_model):" $O/after-training-$s.yaml \
    | grep -q "sumfull-es116\|v18avg3\|19565" && { echo "stale field in $s"; return 3; }; return 0; }
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1
lane() { local ga=$1 gt=$2 pa=$3 pt=$4; shift 4
  local a= b=
  # TS_ONLY=1: suites that only use the TS server (e.g. first-other); no plain-ASR server is started
  if [ "${TS_ONLY:-0}" != 1 ]; then
  CUDA_VISIBLE_DEVICES=$ga MODEL=$M PYTHON=$PY PORT=$pa NAME=$T-asr-$pa GPU_UTIL=${LANE_GPU_UTIL:-0.5} AMPHION_MTP_TOKENS=${LANE_MTP_TOKENS:-0} setsid bash $P/serve.sh asr --max-num-seqs 48 > $L/serve-asr-$pa.log 2>&1 & a=$!
  fi
  if [ "${ASR_ONLY:-0}" != 1 ]; then
  CUDA_VISIBLE_DEVICES=$gt MODEL=$M PYTHON=$PY PORT=$pt NAME=$T-tsasr-$pt GPU_UTIL=${LANE_GPU_UTIL:-0.5} AMPHION_MTP_TOKENS=${LANE_MTP_TOKENS:-0} setsid bash $P/serve.sh tsasr --max-num-seqs 48 > $L/serve-tsasr-$pt.log 2>&1 & b=$!
  fi
  # each server on its own: `kill -0 $a $b` succeeds while either one lives, so a dead server left the lane waiting
  for p in ${a:+$pa} ${b:+$pt}; do until curl -s -m 5 http://127.0.0.1:$p/v1/models >/dev/null; do { [ -z "$a" ] || kill -0 $a 2>/dev/null; } && { [ -z "$b" ] || kill -0 $b 2>/dev/null; } || { echo "server died ($pa/$pt)"; kill -TERM ${a:+-$a} ${b:+-$b} 2>/dev/null; return 1; }; sleep 15; done; done
  echo "servers $pa/$pt ready $(date -u +%FT%TZ)"
  local r=0
  for x in "$@"; do local src=${x%%/*} s=${x##*/}; mk $src $s $pa $pt || { r=1; continue; }
    WANDB_MODE=offline env -u PYTHONPATH ${AE_ENV:-$ENVS/amphion-eval}/bin/ae open-audio-llm after-training --handoff $O/handoff.json --config $O/after-training-$s.yaml > $L/eval-$s.log 2>&1
    e=$?; echo "$T $s exit=$e $(date -u +%FT%TZ)"; [ $e = 0 ] || r=1; wbsync $s & done
  # wait for the whole process groups (the EngineCore outlives the API server): a lane started next on these GPUs
  # otherwise profiles memory while it is being freed and vLLM aborts ("Initial free memory ... current free memory")
  kill -TERM ${a:+-$a} ${b:+-$b}; wait $a $b 2>/dev/null; while { [ -n "$a" ] && pgrep -g $a >/dev/null; } || { [ -n "$b" ] && pgrep -g $b >/dev/null; }; do sleep 5; done; wait; return $r; }
source /workspace/workspace/mingdong/.config/open-audio-llm/wandb-cluster.sh >/dev/null 2>&1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 AMPHION_EVAL_HOME=/workspace/data/ae-state
# W&B goes through a dev-machine forwarder that only admits listed node IPs; WB_PROXY picks which one.
WB=${WB_PROXY:-http://10.119.17.252:17920}
export WANDB_HTTP_PROXY=$WB WANDB_HTTPS_PROXY=$WB
# W&B is only a record (user, 12-04): each suite records offline, so W&B can never fail or stall an evaluation; after the
# suite its run (the "output" of the log's last line) is uploaded in the background, bounded. What did not upload is
# listed as "pending" in logs/wandb-sync.txt; wandb_backfill.sh uploads it from the dev machine.
wbsync() { local out d; out=$(tail -1 $L/eval-$1.log | python3 -c "import json,sys; print(json.load(sys.stdin)['output'])" 2>/dev/null) || return 0
  for d in $out/wandb/offline-run-*; do [ -d "$d" ] || continue
    timeout 300 ${AE_ENV:-$ENVS/amphion-eval}/bin/python -m wandb sync "$d" > /dev/null 2>&1 && echo "synced $d" || echo "pending $d"
  done >> $L/wandb-sync.txt; }
export AUDIO_DATA_CATALOG=${CATALOG:-/workspace/data/registry/catalog} AUDIO_DATA_ROOTS_FILE=${ROOTS:-/workspace/data/registry/roots.json}
pids=(); i=0
W=2; [ "${ASR_ONLY:-0}" = 1 ] && W=1
# ONE_GPU=1: both servers of a lane on one GPU (with LANE_GPU_UTIL, e.g. 0.12 each on a shared dev card), one GPU per lane
TO=1; [ "${ONE_GPU:-0}" = 1 ] && { W=1; TO=0; }
# preflight before any server starts: every lane's GPUs exist on this node and every suite has a template. An unquoted
# lane list splits into one lane per suite and walks past the last GPU (12-10, pt-pt rest rc=1); stop here instead.
NG=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU'); i=0; bad=0
for spec in "$@"; do g=$((GB+W*i+TO)); [ $g -lt $NG ] || { echo "preflight: lane $((i+1)) needs GPU $g, node has $NG"; bad=1; }
  for x in $spec; do [ -f $G/${x%%/*}/after-training-${x##*/}.yaml ] || { echo "preflight: no template for suite $x in $G"; bad=1; }; done
  i=$((i+1)); done
[ $bad = 0 ] || { echo "$T preflight failed, nothing started $(date -u +%FT%TZ)"; exit 4; }
i=0
for spec in "$@"; do lane $((GB+W*i)) $((GB+W*i+TO)) $((PB+10*i)) $((PB+10*i+1)) $spec & pids+=($!); i=$((i+1)); sleep 60; done
rc=0; for x in "${pids[@]}"; do wait $x || rc=1; done; echo "$T evals done rc=$rc $(date -u +%FT%TZ)"; exit $rc
