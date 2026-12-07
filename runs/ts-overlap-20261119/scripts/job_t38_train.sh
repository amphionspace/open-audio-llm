#!/usr/bin/env bash
# tasks/38 (stage 1 with enrollment-paired samples) ACP 2-node job, = job_t31_train.sh dialog arm + PAIR_SIM (README of tasks/38). Base: task 29's simneg-asr training (job_t29_train.sh: start 11.17, LLM
# frozen, audio tower trained; simulated scenes CE + mask aux with the generator's target-absent scenes; replay KL plus
# the plain-ASR replay KL; the meeting stream; 30k steps) with
#   - final v4 text: POOLS=train_final4, configs/train-data-{enc,asr}replay-t31.yaml (make_t31_configs.py);
#   - the deployment-rule meeting enrollments: task31-meeting-plan-first, FIRST_SHARE 0.8;
# and per ARM
#   dialog:   plus the dialogue KL stream (DIALOG_KL=1; half built dialogues, half real clips of task31-dialog-real), the candidate;
#   nodialog: without it, the control.
# Checkpoints every 10k steps. No evaluation on the nodes: the gate runs on the deployment stack afterwards.
# Runs the copy in the durable runtime dir task31-stage1/runtime (gen/, tse/, stems_lib.py; SHA256SUMS there).
# W&B goes through the dev-machine forwarder 10.119.18.112:17922 (node 0's IP admitted, then wandb-ready).
# usage: job_t31_train.sh OUT_DIR TAG ARM
set -u
NR=${SENSECORE_PYTORCH_NODE_RANK:-0}; NN=${SENSECORE_PYTORCH_NNODES:-1}; O=$1; TAG=$2; ARM=$3; mkdir -p $O/logs
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
D=/workspace/data/ts-overlap-20261119; R=$D/task38-stage1-paired/runtime
echo "node $NR of $NN ip $(hostname -I) master ${MASTER_ADDR:-?}:${MASTER_PORT:-?} $(date -u +%FT%TZ)" > $O/logs/node-$NR.txt
export POOLS=train_final4 REPLAY_CONFIG=$E/configs/train-data-encreplay-t31.yaml MEETING_PLAN=$D/task31-meeting-plan-pair/plan HEAD_LAYERS=5,11
export PAIR_SIM=${PAIR_SIM:-0.5} PAIR_MEET=${PAIR_MEET:-0.5} SIM_NEG=0.15 SPK_EMB=$D/task29-simneg-asranchor/speaker-embeddings.npz
export ASR_REPLAY_CONFIG=$E/configs/train-data-asrreplay-t31.yaml ASR_REPLAY_WORKERS=4 FIRST_SHARE=0.8
case $ARM in
  pair|dialog) export DIALOG_KL=1 DIALOG_REAL=$D/task31-dialog-real/dialog-real.jsonl ;;
  nodialog) ;;
  *) echo "unknown ARM $ARM" >> $O/logs/node-$NR.txt; exit 2 ;;
esac
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 AUDIO_DATA_ROOTS_FILE=/workspace/data/registry/roots.json
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NCCL_IB_TIMEOUT=22 NCCL_IB_RETRY_CNT=13 NCCL_IB_AR_THRESHOLD=0
export PYTHONPATH=$E/shared/code-v4/src:$E/shared/code-v4/audio-data-contract-src
source /workspace/workspace/mingdong/.config/open-audio-llm/wandb-cluster.sh >/dev/null 2>&1
export WANDB_HTTP_PROXY=http://10.119.18.112:17922 WANDB_HTTPS_PROXY=http://10.119.18.112:17922 WANDB_DIR=$O WANDB_READY_FILE=$O/wandb-ready
ENV=/workspace/workspace/mingdong/miniconda3/envs/oal-train/bin
$ENV/torchrun --nnodes $NN --node_rank $NR --nproc_per_node 8 --master_addr $MASTER_ADDR --master_port $MASTER_PORT \
  $R/probe/ft_enc_replay.py $O/ckpt ${STEPS:-30000} 4 4 4.0 $TAG ${SAVE_EVERY:-10000} 1.0 6 > $O/logs/train-node$NR.log 2>&1
echo "train rc=$? node $NR $(date -u +%FT%TZ)" >> $O/logs/node-$NR.txt
chmod -R a+rX $O
