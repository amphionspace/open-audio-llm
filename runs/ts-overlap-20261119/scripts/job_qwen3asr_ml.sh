#!/usr/bin/env bash
# tasks/36 follow-up: the original Qwen3-ASR-1.7B on the five new-language plain ASR test sets (ru/ja/ko/id asr-test v1,
# th-asr-test v2), the reference the next round's new-language gate needs (tasks/36 README "对下一轮的含义"). Third-party
# baseline, so the official inference (AGENTS.md "Inference Backend"): plain `vllm serve` of the model card, vLLM 0.18.0
# (envs/vllm-serving, the env the data side already serves this model with), no deploy pack, no MTP. One GPU and one
# server per language; scoring as tasks/36 (ml venv, amphion-eval c9a16e1, native scoring v7), reuse off.
# usage: job_qwen3asr_ml.sh NAME TAG [SUB]   (submitted by job_t31_gate_submit.sh qwen3-asr-1.7b TAG job_qwen3asr_ml.sh
# ml-baseline; logs under /workspace/data/ts-overlap-20261119/SUB/gate-TAG/logs, configs in configs/eval-TAG/)
set -u; umask 000
NAME=$1; T=$2; SUB=${3:-ml-baseline}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; ENVS=/workspace/workspace/mingdong/miniconda3/envs
M=/workspace/model/Qwen3-ASR-1.7B; AE_ENV=/workspace/data/ts-overlap-20261119/ml-baseline/ae-c9a16e1-venv
L=/workspace/data/ts-overlap-20261119/$SUB/gate-$T/logs; O=$E/configs/eval-$T; mkdir -p $O
echo "node ip $(hostname -I) $(date -u +%FT%TZ)" > $L/node-0.txt
st() { echo "$1 $(date -u +%FT%TZ)" >> $L/status.txt; }
st start; st "vllm $($ENVS/vllm-serving/bin/python -c 'import vllm; print(vllm.__version__)')"
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1
# eval-set and data-catalog locations as eval_lanes.sh sets them
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 AMPHION_EVAL_HOME=/workspace/data/ae-state
export AUDIO_DATA_CATALOG=/workspace/data/registry/catalog AUDIO_DATA_ROOTS_FILE=/workspace/data/registry/roots.json
WB=http://10.119.18.112:17922; export WANDB_HTTP_PROXY=$WB WANDB_HTTPS_PROXY=$WB
source /workspace/workspace/mingdong/.config/open-audio-llm/wandb-cluster.sh >/dev/null 2>&1
python3 - "$M" "$NAME" > $O/handoff.json <<'PY'
import json, sys
print(json.dumps({"framework": "open-audio-llm", "schema_version": 2, "checkpoint": sys.argv[1], "base_model": "", "tuner_type": "full",
                  "selection": "final", "global_step": 0, "training_run": sys.argv[2]}))
PY
one() { local i=$1 s=$2 p=$((19900 + 10 * $1)) name=$T-asr-$((19900 + 10 * $1))
  CUDA_VISIBLE_DEVICES=$i setsid $ENVS/vllm-serving/bin/vllm serve $M --served-model-name $name --port $p > $L/serve-$s.log 2>&1 & local a=$!
  until curl -s -m 5 http://127.0.0.1:$p/v1/models > /dev/null; do kill -0 $a 2>/dev/null || { echo "$s server died"; return 1; }; sleep 15; done
  sed -E -e "s#^model_name: .*#model_name: $NAME#" -e "s#^output_root: .*#output_root: /workspace/data/ae-runs/$NAME#" \
      -e "s#^server_url: .*#server_url: http://127.0.0.1:$p#" -e "s#^served_model: .*#served_model: $name#" \
      $E/configs/ml-templates/ml/after-training-$s.yaml > $O/after-training-$s.yaml
  echo "reuse: false" >> $O/after-training-$s.yaml
  WANDB_MODE=offline env -u PYTHONPATH $AE_ENV/bin/ae open-audio-llm after-training --handoff $O/handoff.json --config $O/after-training-$s.yaml > $L/eval-$s.log 2>&1
  local e=$?; echo "$s exit=$e $(date -u +%FT%TZ)"
  local out d; out=$(tail -1 $L/eval-$s.log | python3 -c "import json,sys; print(json.load(sys.stdin)['output'])" 2>/dev/null)
  for d in ${out:+$out/wandb/offline-run-*}; do [ -d "$d" ] || continue
    timeout 300 $AE_ENV/bin/python -m wandb sync "$d" > /dev/null 2>&1 && echo "synced $d" || echo "pending $d"; done >> $L/wandb-sync.txt
  kill -TERM -$a; wait $a 2>/dev/null; return $e; }
i=0; pids=()
for s in ruasr jaasr koasr idasr thasr; do one $i $s >> $L/lanes.log 2>&1 & pids+=($!); i=$((i + 1)); done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
st "qwen3asr rc=$rc"; st done
