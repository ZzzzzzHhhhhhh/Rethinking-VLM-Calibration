#!/usr/bin/env bash
# Launcher for LLaVA-NeXT-8B joint vs. factorized calibration (SparseGPT / Wanda / TAMP / ATV).
# Requires applying scripts/install_llava_overlay.sh to third_party/TAMP first.
set -euo pipefail

TAMP_DIR="${TAMP_DIR:-third_party/TAMP}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to LLaVA-NeXT-8B}"
DATA_PATH="${DATA_PATH:?Set DATA_PATH to calibration ShareGPT4V JSON}"
TASK_SPLIT_PATH="${TASK_SPLIT_PATH:?Set TASK_SPLIT_PATH to task split JSON}"
IMAGE_FOLDER="${IMAGE_FOLDER:-data}"
PRUNE_METHOD="${PRUNE_METHOD:-atv}"        # sparsegpt | wanda | tamp | atv
MODALITY="${MODALITY:-multimodal}"         # multimodal (joint) | text (factorized)
LLM_SPARSITY="${LLM_SPARSITY:-0.5}"
VIT_SPARSITY="${VIT_SPARSITY:-0.0}"        # 0.5 for SparseGPT/Wanda (V+L), 0.0 for TAMP/ATV (L-only)
NSAMPLES="${NSAMPLES:-128}"
SEED="${SEED:-42}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/llava/${PRUNE_METHOD}_${MODALITY}_s${LLM_SPARSITY}_seed${SEED}}"

mkdir -p "$OUTPUT_DIR"
cd "$TAMP_DIR"
python llava/evaluate.py \
  --model_path "$MODEL_PATH" \
  --data_path "$DATA_PATH" \
  --task_split_path "$TASK_SPLIT_PATH" \
  --image_folder "$IMAGE_FOLDER" \
  --is_multimodal \
  --prune_method "$PRUNE_METHOD" \
  --calibration_modality "$MODALITY" \
  --llm_sparsity_ratio "$LLM_SPARSITY" \
  --vit_sparsity_ratio "$VIT_SPARSITY" \
  --nsamples "$NSAMPLES" \
  --seed "$SEED" \
  --save_model "$OUTPUT_DIR"
