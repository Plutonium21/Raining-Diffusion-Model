#!/bin/bash

# inference.sh — Inference/evaluation script for Raining Diffusion Model
#
# Usage:
#   bash inference.sh --resume ../ckpts/OutdoorRain_ddpm.pth.tar
#
# Optional:
#   bash inference.sh \
#       --resume ../ckpts/OutdoorRain_ddpm_best.pth.tar \
#       --config outdoorrain.yaml \
#       --test_set rainfog \
#       --sampling_timesteps 25 \
#       --grid_r 16 \
#       --image_folder results/images/

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="$SCRIPT_DIR"
cd "$MODEL_DIR"

echo "========================================"
echo "  Raining Diffusion Model — Inference"
echo "========================================"
echo "Working directory: $(pwd)"

# ── Check Python ──────────────────────────────────────────────────────────────
if command -v python &> /dev/null; then
  PY=python
elif command -v python3 &> /dev/null; then
  PY=python3
else
  echo "[ERROR] Neither python nor python3 found. Install Python in WSL."
  exit 1
fi

# ── Defaults ──────────────────────────────────────────────────────────────────
CONFIG="outdoorrain.yaml"
RESUME=""
TEST_SET="rainfog"
SAMPLING_TIMESTEPS=25
GRID_R=16
IMAGE_FOLDER="results/images/"

# ── Parse command line arguments ──────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case $1 in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --resume)
      RESUME="$2"
      shift 2
      ;;
    --test_set)
      TEST_SET="$2"
      shift 2
      ;;
    --sampling_timesteps)
      SAMPLING_TIMESTEPS="$2"
      shift 2
      ;;
    --grid_r)
      GRID_R="$2"
      shift 2
      ;;
    --image_folder)
      IMAGE_FOLDER="$2"
      shift 2
      ;;
    *)
      echo "[ERROR] Unknown option: $1"
      exit 1
      ;;
  esac
done

# ── Validations ───────────────────────────────────────────────────────────────
if [ ! -f "configs/$CONFIG" ]; then
    echo "[ERROR] Config file not found: configs/$CONFIG"
    exit 1
fi
echo "[OK] Config found: configs/$CONFIG"

if [ ! -d "../Datasets/train/clear" ]; then
    echo "[ERROR] Clear images directory not found at ../Datasets/train/clear"
    exit 1
fi

if [ ! -d "../Datasets/train/rainy" ]; then
    echo "[ERROR] Rainy images directory not found at ../Datasets/train/rainy"
    exit 1
fi
echo "[OK] Dataset directories found."

if [ -z "$RESUME" ]; then
    echo "[ERROR] You must provide a checkpoint path with --resume"
    echo "Example:"
    echo "  bash inference.sh --resume ../ckpts/OutdoorRain_ddpm.pth.tar"
    exit 1
fi

if [ ! -f "$RESUME" ]; then
    echo "[ERROR] Checkpoint not found: $RESUME"
    exit 1
fi
echo "[OK] Checkpoint found: $RESUME"

mkdir -p "$IMAGE_FOLDER"
echo "[OK] Output folder ready: $IMAGE_FOLDER"

# ── Run Inference Generation ──────────────────────────────────────────────────
echo ""
echo "Starting inference generation pass..."
echo "----------------------------------------"

$PY utils/eval_diffusion.py \
    --config "$CONFIG" \
    --resume "$RESUME" \
    --test_set "$TEST_SET" \
    --sampling_timesteps "$SAMPLING_TIMESTEPS" \
    --grid_r "$GRID_R" \
    --image_folder "$IMAGE_FOLDER"

echo "----------------------------------------"
echo "[OK] Inference generation complete."
echo ""

# ── Run Advanced Metrics Benchmark (FID, KID, Content, Style) ─────────────────
echo "Launching Advanced Quality Metrics Evaluator..."
echo "--------------------------------------------------"

# Resolve reference path to ground-truth rainy images used to compute target distributions
REF_DIR="../Datasets/train/rainy"

# Dataset name must match config.data.dataset exactly ("OutdoorRain")
DATASET_NAME="OutdoorRain"

# Call the metrics evaluation framework python module
$PY calculate_advanced_metrics.py \
  --gen_dir "${IMAGE_FOLDER}/${DATASET_NAME}/${TEST_SET}" \
  --ref_dir "$REF_DIR" \
  --img_size 128

echo "--------------------------------------------------"
echo "[OK] Quality metrics evaluation finished."