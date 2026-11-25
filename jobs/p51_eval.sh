#!/bin/bash
# P51: IoU zachránených modelov na nevidených pároch ich foldu (rovnaký kód ako P50).
#   sbatch ~/dp/jobs/p51_eval.sh fp32
#SBATCH --job-name=p51_eval
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"
export YOLO26_HUGE_FILTER=0 YOLO26_LARGE_BLOB_FILTERS=0
TAG="${1:?fp32|repair|orig}"
SPECS=()
for K in 0 1 2 3 4; do
  S=""
  for w in "$PROJECT_DIR"/weights/p51_cv_fold${K}_${TAG}_s*_best.pt; do
    [ -f "$w" ] || continue
    b=$(basename "$w" _best.pt); S="${S:+$S,}$b"
  done
  [ -n "$S" ] && SPECS+=("$K=$S")
done
echo "modely: ${SPECS[*]}"
python -u tools/p50_seed_ensemble_cv.py --out "$PROJECT_DIR/results/p51/$TAG" --seeds "${SPECS[@]}" \
    --cache-dir "$PROJECT_DIR/results/p42_area/cache" --weights-dir "$PROJECT_DIR/weights" \
    --dataset-root "$PROJECT_DIR/datasets/Dataset/!masks_for_training"
