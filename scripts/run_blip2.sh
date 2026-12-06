#!/usr/bin/env bash
# Example launcher for BLIP-2 FlanT5-XL joint vs. factorized calibration.
# Requires applying scripts/install_blip2_overlay.sh to third_party/ECoFLaP/LAVIS first.
set -euo pipefail

LAVIS_DIR="${LAVIS_DIR:-third_party/ECoFLaP/LAVIS}"
CFG_PATH="${CFG_PATH:?Set CFG_PATH to your BLIP-2 calibration YAML}"
PRUNING_METHOD="${PRUNING_METHOD:-blipt5_wanda_pruner}"   # blipt5_sparsegpt_pruner | blipt5_wanda_pruner | blipt5_tamp_pruner | blipt5_atv_pruner
CALIB_MODE="${CALIB_MODE:-multimodal}"                    # multimodal (joint) | t5_c4_text (factorized LLM) | vit_image_only (factorized ViT)
KEEP_RATIO="${KEEP_RATIO:-0.5}"                           # 0.5 => 50% sparsity
T5_PRUNE_SPEC="${T5_PRUNE_SPEC:-24-${KEEP_RATIO}-1.0-1.0}"
VIT_PRUNE_SPEC="${VIT_PRUNE_SPEC:-39-${KEEP_RATIO}-1.0-1.0}"
NSAMPLES="${NSAMPLES:-128}"
JOB_ID="${JOB_ID:-blip2_${PRUNING_METHOD}_${CALIB_MODE}_k${KEEP_RATIO}}"
TEXT_CALIB_JSON="${TEXT_CALIB_JSON:-}"                    # Required when CALIB_MODE=t5_c4_text

EXTRA_ARGS=()
if [[ "$CALIB_MODE" == "t5_c4_text" ]]; then
  : "${TEXT_CALIB_JSON:?Set TEXT_CALIB_JSON for factorized text-only T5 calibration}"
  EXTRA_ARGS+=(--prune_calib_mode t5_c4_text --c4_calib_json "$TEXT_CALIB_JSON" --no_prune_vit)
elif [[ "$CALIB_MODE" == "vit_image_only" ]]; then
  EXTRA_ARGS+=(--prune_calib_mode vit_image_only --no_prune_t5)
else
  EXTRA_ARGS+=(--prune_calib_mode multimodal)
fi

cd "$LAVIS_DIR"
python -m torch.distributed.run --nproc_per_node=1 evaluate_blip.py \
  --cfg-path "$CFG_PATH" \
  --pruning_method "$PRUNING_METHOD" \
  --t5_prune_spec "$T5_PRUNE_SPEC" \
  --vit_prune_spec "$VIT_PRUNE_SPEC" \
  --num_data "$NSAMPLES" \
  --job_id "$JOB_ID" \
  --save_pruned_model \
  "${EXTRA_ARGS[@]}"
