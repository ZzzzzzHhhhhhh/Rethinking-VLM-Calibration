#!/usr/bin/env bash
# Launcher for Qwen3-VL-8B native ATV / TAMP pruning (joint vs. factorized).
set -euo pipefail

ROOT_DIR="${ROOT_DIR:?Set ROOT_DIR containing model/Qwen3-VL-8B-Instruct}"
RUN_DIR="${RUN_DIR:?Set RUN_DIR containing calibration_preparation_v1/calibration.json}"
JOB_DIR="${JOB_DIR:-outputs/qwen3vl/job}"
READINESS_JSON="${READINESS_JSON:?Set READINESS_JSON path}"
VARIANT="${VARIANT:-atv_joint}"            # atv_joint | tamp_joint | separate_atv | separate_tamp
SOURCE="${SOURCE:-mmbench}"                # mmbench | mmmu | okvqa | mathvista | chartqa
PHASE="${PHASE:-prune}"                    # prune | accept | eval_mmbench | eval_mmmu | eval_okvqa | eval_mathvista | eval_chartqa

OUT_DIR="$JOB_DIR/phases/$PHASE"
mkdir -p "$OUT_DIR"

python -m vlm_calib.qwen3vl.runner \
  --root "$ROOT_DIR" \
  --run "$RUN_DIR" \
  --job "$JOB_DIR" \
  --output "$OUT_DIR" \
  --readiness "$READINESS_JSON" \
  --phase "$PHASE" \
  --variant "$VARIANT" \
  --source "$SOURCE"
