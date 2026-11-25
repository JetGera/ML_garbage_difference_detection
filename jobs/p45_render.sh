#!/bin/bash
# Obrázky masiek SAM 3 k P45 (tools/p45_render_sam3.py).
#SBATCH --job-name=p45_render
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"
export YOLO26_HUGE_FILTER=0 YOLO26_LARGE_BLOB_FILTERS=0 HF_HUB_OFFLINE=1
"$HOME/venvs/gdino/bin/python" -u tools/p45_render_sam3.py --pairs 2:10 0:32 3:67 2:14 4:26 2:15 \
    --out "$PROJECT_DIR/results/p45/render" --segmenter "$PROJECT_DIR/weights/sam3.pt" \
    --cache-dir "$PROJECT_DIR/results/p42_area/cache" --weights-dir "$PROJECT_DIR/weights" \
    --dataset-root "$PROJECT_DIR/datasets/Dataset/!masks_for_training"
