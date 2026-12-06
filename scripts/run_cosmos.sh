#!/usr/bin/env bash
# Unified launcher for Cosmos3-Edge Reasoner pruning (Wanda / SparseGPT / TAMP / ATV).
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to Cosmos3-Edge}"
METHOD="${METHOD:-atv}"                    # atv | tamp | wanda | sparsegpt
PROTOCOL="${PROTOCOL:-joint}"              # joint | separate
CALIB_PRESET="${CALIB_PRESET:-mmbench}"    # mmbench | mmmu | okvqa
AR_SPARSITY="${AR_SPARSITY:-0.5}"
VISION_SPARSITY="${VISION_SPARSITY:-0.0}"  # 0.5 for wanda/sparsegpt (V+L), 0.0 for atv/tamp (L-only)
NSAMPLES="${NSAMPLES:-128}"
SEED="${SEED:-42}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/cosmos/${METHOD}_${PROTOCOL}_${CALIB_PRESET}_s${AR_SPARSITY}_seed${SEED}}"

case "$METHOD" in
  atv)       MODULE="vlm_calib.cosmos.prune_atv" ;;
  tamp)      MODULE="vlm_calib.cosmos.prune_tamp" ;;
  wanda)     MODULE="vlm_calib.cosmos.prune_wanda" ;;
  sparsegpt) MODULE="vlm_calib.cosmos.prune_sparsegpt" ;;
  *)
    echo "Unknown METHOD=$METHOD (expected: atv | tamp | wanda | sparsegpt)"
    exit 1
    ;;
esac

mkdir -p "$OUTPUT_DIR"
python -m "$MODULE" \
  --model-path "$MODEL_PATH" \
  --protocol "$PROTOCOL" \
  --calibration-preset "$CALIB_PRESET" \
  --ar-sparsity "$AR_SPARSITY" \
  --vision-sparsity "$VISION_SPARSITY" \
  --nsamples "$NSAMPLES" \
  --seed "$SEED" \
  --output-dir "$OUTPUT_DIR" \
  --save-model
