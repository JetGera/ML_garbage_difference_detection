#!/bin/bash
# Meranie celého pipeline na H200 — cieľová platforma pre «<= 3 s na pár».
#   sbatch ~/dp/jobs/bench_pipe.sh <váhy.pt> [párov] [--no-artifacts]

#SBATCH --job-name=bench_pipe
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
W="${1:-p1_tiles_neg_best.pt}"
N="${2:-8}"
EXTRA="${3:-}"
export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/$W"
export EFFICIENTNET_CLS_WEIGHTS="$PROJECT_DIR/weights/efficientnet_best.pt"
cd "$HOME/dp/projekt"
echo "váhy: $W | párov: $N | $EXTRA"
nvidia-smi --query-gpu=name --format=csv,noheader
echo
D="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
for M in yolo26_seg hybrid; do
  echo "############################################################"
  echo "##  METÓDA: $M"
  echo "############################################################"
  echo "--- so zápisom artefaktov:"
  python -u tools/benchmark_pipeline.py --pairs-root "$D" --limit "$N" --device cuda --method "$M" || echo "  metóda $M zlyhala"
  echo
  echo "--- bez zápisu artefaktov (produkčný režim):"
  python -u tools/benchmark_pipeline.py --pairs-root "$D" --limit "$N" --device cuda --method "$M" --no-artifacts || echo "  metóda $M zlyhala"
  echo
done
