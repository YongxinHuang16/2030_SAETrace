#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

PYTHON="${PYTHON:-python}"
CONFIG_PATH="${CONFIG_PATH:-task_config.json}"
OUTPUT_PATH="${OUTPUT_PATH:-outputs/result.json}"
RESULTS_DIR="${RESULTS_DIR:-outputs/results}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
DEVICE="${DEVICE:-cuda:0}"
HF_DEVICE="${HF_DEVICE:-0}"

exec env CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" \
  "$PYTHON" SAETrace_infer.py \
  --config_path "$CONFIG_PATH" \
  --output_path "$OUTPUT_PATH" \
  --results_dir "$RESULTS_DIR" \
  --device "$DEVICE" \
  --hf_device "$HF_DEVICE" \
  "$@"
