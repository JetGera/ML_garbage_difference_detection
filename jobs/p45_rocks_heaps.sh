#!/bin/bash
# P45: sémantický filter „kamene“ (CLIP na výrezoch inštancií) a zjemnenie kôp segmentátorom
# na modeloch foldov P27 (len nevidené páry, surové predikcie z keše P42). Detaily v tools/p45_rocks_heaps_cv.py.
#
#   sbatch --array=0-9 ~/dp/jobs/p45_rocks_heaps.sh                 # 0–4 rocks, 5–9 heaps (SAM 2.1)
#   sbatch --array=5-9 ~/dp/jobs/p45_rocks_heaps.sh sam3.pt sam3_   # kopy so SAM 3 (keď budú váhy)

#SBATCH --job-name=p45_rh
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"
export YOLO26_HUGE_FILTER=0 YOLO26_LARGE_BLOB_FILTERS=0 HF_HUB_OFFLINE=1
I=$SLURM_ARRAY_TASK_ID
SEG="${1:-sam2.1_b.pt}"
TAG="${2:-}"
if [ "$I" -le 4 ]; then MODE=rocks; K=$I; else MODE=heaps; K=$((I - 5)); fi
echo "=== P45 $MODE fold $K | $SEG | $(hostname) ==="
"$HOME/venvs/gdino/bin/python" -u tools/p45_rocks_heaps_cv.py "$MODE" --folds "$K" --device cuda \
    --out "$PROJECT_DIR/results/p45" --cache-dir "$PROJECT_DIR/results/p42_area/cache" \
    --dataset-root "$PROJECT_DIR/datasets/Dataset/!masks_for_training" \
    --segmenter "$PROJECT_DIR/weights/$SEG" --tag "$TAG"
