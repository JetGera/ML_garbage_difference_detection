#!/bin/bash
# P42: plošné filtre postprocesu (smietka / kamienok) na modeloch krížovej validácie P27,
# jeden fold na úlohu. Inferencia je malá, ťažké je CPU dodatočné spracovanie (zlučovanie masiek
# v plnom rozlíšení), preto cpu_short.
#
#   sbatch --array=0-4 ~/dp/jobs/p42_area_filters.sh

#SBATCH --job-name=p42_area
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=cpu_short
#SBATCH --account=perun26011508
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"
export YOLO26_HUGE_FILTER=0
export YOLO26_LARGE_BLOB_FILTERS=0
export PYTHONIOENCODING=utf-8

K=$SLURM_ARRAY_TASK_ID
echo "=== P42 fold $K | $(hostname) ==="
python -u tools/sweep_area_filters_cv.py --folds "$K" --device cpu \
    --weights-dir "$PROJECT_DIR/weights" \
    --dataset-root "$PROJECT_DIR/datasets/Dataset/!masks_for_training" \
    --out "$PROJECT_DIR/results/p42_area"
