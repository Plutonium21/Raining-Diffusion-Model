#!/bin/bash

# train.sh — Training script for Raining Diffusion Model
# Usage:
#   bash train.sh
#   bash train.sh --resume ../ckpts/OutdoorRain_ddpm.pth.tar

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="$SCRIPT_DIR"
cd "$MODEL_DIR"

echo "========================================"
echo "  Raining Diffusion Model — Training"
echo "========================================"
echo "Working directory: $(pwd)"

if command -v python &> /dev/null; then
  PY=python
elif command -v python3 &> /dev/null; then
  PY=python3
else
  echo "[ERROR] Neither python nor python3 found. Install Python in WSL."
  exit 1
fi

DATASET_CLEAR="../Datasets/train/clear"
DATASET_RAINY="../Datasets/train/rainy"

if [ ! -d "$DATASET_CLEAR" ]; then
    echo "[ERROR] Clear images directory not found at: $DATASET_CLEAR"
    exit 1
fi

if [ ! -d "$DATASET_RAINY" ]; then
    echo "[ERROR] Rainy images directory not found at: $DATASET_RAINY"
    exit 1
fi

echo "[OK] Dataset directories found."

CONFIG="outdoorrain.yaml"
if [ ! -f "configs/$CONFIG" ]; then
    echo "[ERROR] Config file not found at: configs/$CONFIG"
    exit 1
fi

echo "[OK] Config found: configs/$CONFIG"

mkdir -p ../ckpts
echo "[OK] Checkpoint directory ready: ../ckpts"

RESUME_ARG=""
if [ "$1" == "--resume" ] && [ -n "$2" ]; then
    if [ -f "$2" ]; then
        RESUME_ARG="--resume $2"
        echo "[OK] Resuming from checkpoint: $2"
    else
        echo "[WARNING] Checkpoint file not found at: $2 — starting fresh."
    fi
fi

echo ""
echo "Starting training..."
echo "----------------------------------------"
$PY utils/train_diffusion.py --config "$CONFIG" $RESUME_ARG

echo ""
echo "========================================"
echo "  Training complete."
echo "  Checkpoints saved in: ../ckpts/"
echo "========================================"