#!/usr/bin/env bash
# Launcher for Qwen2-VL-7B joint vs. factorized calibration (ATV / TAMP).
# Supports sparsity sweeps (0.4 / 0.5 / 0.6) and calibration budget sweeps (64 / 128 / 256).
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to Qwen2-VL-7B-Instruct}"
DATA_PATH="${DATA_PATH:?Set DATA_PATH to calibration ShareGPT4V JSON}"
TASK_SPLIT_PATH="${TASK_SPLIT_PATH:?Set TASK_SPLIT_PATH to task split JSON}"
IMAGE_FOLDER="${IMAGE_FOLDER:-data}"
PRUNE_METHOD="${PRUNE_METHOD:-atv}"        # atv | tamp | wanda
MODALITY="${MODALITY:-multimodal}"         # multimodal (joint) | text (factorized)
SPARSITY="${SPARSITY:-0.5}"                # e.g., 0.4, 0.5, 0.6
NSAMPLES="${NSAMPLES:-128}"                # e.g., 64, 128, 256
SEED="${SEED:-42}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/qwen2vl/${PRUNE_METHOD}_${MODALITY}_s${SPARSITY}_n${NSAMPLES}_seed${SEED}}"

mkdir -p "$OUTPUT_DIR"
python -m vlm_calib.qwen2vl.prune \
  --model_path "$MODEL_PATH" \
  --data_path "$DATA_PATH" \
  --task_split_path "$TASK_SPLIT_PATH" \
  --image_folder "$IMAGE_FOLDER" \
  --prune_method "$PRUNE_METHOD" \
  --calibration_modality "$MODALITY" \
  --sparsity_ratio "$SPARSITY" \
  --nsamples "$NSAMPLES" \
  --seed "$SEED" \
  --save_model "$OUTPUT_DIR"
