#!/usr/bin/env bash
# Overlay vlm_calib/llava and vlm_calib/protocol onto a clean TAMP checkout.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/install_llava_overlay.sh <path-to-TAMP>"
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAMP_DIR="$(cd "$1" && pwd)"

if [[ ! -d "$TAMP_DIR/llava" ]]; then
  echo "Error: $TAMP_DIR does not look like a TAMP directory."
  exit 1
fi

echo "[1/3] Copying LLaVA-NeXT pruning and evaluation core..."
cp "$REPO_ROOT/vlm_calib/llava/evaluate.py" "$TAMP_DIR/llava/evaluate.py"
mkdir -p "$TAMP_DIR/llava/pruners"
cp "$REPO_ROOT/vlm_calib/llava/pruners/"*.py "$TAMP_DIR/llava/pruners/"
cp "$REPO_ROOT/vlm_calib/protocol/calibration_answers.py" "$TAMP_DIR/llava/pruners/calibration_answers.py"

echo "[2/3] Copying local lmms-eval task definitions..."
mkdir -p "$TAMP_DIR/lmms_tasks"
cp -R "$REPO_ROOT/vlm_calib/llava/lmms_tasks/"* "$TAMP_DIR/lmms_tasks/"

echo "[3/3] Copying canonical calibration protocol helpers..."
for f in partition_core.py disjoint_eval.py full_eval_policy.py mathvista_scoring.py mathvista_lmms.py mathvista_blip_eval.py; do
  cp "$REPO_ROOT/vlm_calib/protocol/$f" "$TAMP_DIR/$f"
done

echo "Done. Install TAMP and this package in your LLaVA environment:"
echo "  pip install -e $TAMP_DIR"
echo "  pip install -e $REPO_ROOT"
