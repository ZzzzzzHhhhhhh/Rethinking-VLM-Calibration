#!/usr/bin/env bash
# Overlay vlm_calib/blip2 and vlm_calib/protocol onto a clean ECoFLaP/LAVIS checkout.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/install_blip2_overlay.sh <path-to-ECoFLaP/LAVIS>"
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAVIS_DIR="$(cd "$1" && pwd)"

if [[ ! -d "$LAVIS_DIR/lavis" ]]; then
  echo "Error: $LAVIS_DIR does not look like an ECoFLaP/LAVIS directory."
  exit 1
fi

echo "[1/4] Copying BLIP-2 pruning & unimodal calibration modules..."
cp "$REPO_ROOT/vlm_calib/blip2/evaluate_blip.py" "$LAVIS_DIR/evaluate_blip.py"
cp "$REPO_ROOT/vlm_calib/blip2/unimodal_prune.py" "$LAVIS_DIR/lavis/compression/unimodal_prune.py"
cp "$REPO_ROOT/vlm_calib/blip2/blip2_t5.py" "$LAVIS_DIR/lavis/models/blip2_models/blip2_t5.py"
cp "$REPO_ROOT/vlm_calib/blip2/pruners/"*.py "$LAVIS_DIR/lavis/compression/pruners/"

echo "[2/4] Copying split-checkpoint loader and BLIP-2 data helpers..."
mkdir -p "$LAVIS_DIR/scripts/blip2"
cp "$REPO_ROOT/vlm_calib/blip2/load_blip2_t5_split_ckpts.py" "$LAVIS_DIR/scripts/blip2/"
cp "$REPO_ROOT/vlm_calib/blip2/data/"*.py "$LAVIS_DIR/scripts/blip2/"

echo "[3/4] Copying canonical calibration protocol helpers..."
cp "$REPO_ROOT/vlm_calib/protocol/calibration_answers.py" "$LAVIS_DIR/lavis/compression/calibration_answers.py"
for f in partition_core.py disjoint_eval.py full_eval_policy.py mathvista_scoring.py mathvista_lmms.py mathvista_blip_eval.py; do
  cp "$REPO_ROOT/vlm_calib/protocol/$f" "$LAVIS_DIR/$f"
done

echo "[4/4] Done. Install LAVIS and this package in your BLIP-2 environment:"
echo "  pip install -e $LAVIS_DIR"
echo "  pip install -e $REPO_ROOT"
