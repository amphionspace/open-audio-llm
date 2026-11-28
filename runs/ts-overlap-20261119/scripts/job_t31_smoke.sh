#!/usr/bin/env bash
# tasks/31 (stage 1) local 1-GPU smoke of ft_enc_replay.py with every stream on: task 29's simneg-asr recipe on final v4
# (POOLS=train_final4, the t31 replay configs), the deployment-rule meeting enrollments (plan-first, FIRST_SHARE 0.8) and
# the dialogue KL stream (DIALOG_KL=1, ARM dialog). Run job_t31_preflight.sh first (record indexes).
# SMOKE=1 logs the simulated and meeting streams every 20 steps, W&B offline. Checks: every v4 source loads (record
# indexes built), the three replay KLs ~0 at step 1, meeting_first_frac near 0.8 x availability, the dialogue stream's
# opening share and a printed sample, memory and step time.
# Runs the copy in the durable runtime dir R (gen/, tse/, stems_lib.py next to it; SHA256SUMS there).
# usage: job_t31_smoke.sh GPU [STEPS]
set -u
G=$1; N=${2:-100}
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119
D=/workspace/data/ts-overlap-20261119; R=$D/task31-stage1/runtime; O=$D/task31-stage1/smoke; mkdir -p $O/logs
export POOLS=train_final4 REPLAY_CONFIG=$E/configs/train-data-encreplay-t31.yaml MEETING_PLAN=$D/task31-meeting-plan-first/plan HEAD_LAYERS=5,11
export SIM_NEG=0.15 SPK_EMB=$D/task29-simneg-asranchor/speaker-embeddings.npz ASR_REPLAY_CONFIG=$E/configs/train-data-asrreplay-t31.yaml ASR_REPLAY_WORKERS=4
export FIRST_SHARE=0.8 DIALOG_KL=1 DIALOG_REAL=$D/task31-dialog-real/dialog-real.jsonl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 AUDIO_DATA_ROOTS_FILE=/workspace/data/registry/roots.json HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SMOKE=1 WANDB_MODE=offline WANDB_DIR=$O PYTHONPATH=$E/shared/code-v4/src:$E/shared/code-v4/audio-data-contract-src
echo "start $(hostname -I) gpu $G $(date -u +%FT%TZ)" > $O/logs/node.txt
CUDA_VISIBLE_DEVICES=$G /workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python $R/probe/ft_enc_replay.py $O/ckpt $N 4 4 4.0 t31-smoke 100000 1.0 6 > $O/logs/train.log 2>&1
echo "train rc=$? $(date -u +%FT%TZ)" >> $O/logs/node.txt
