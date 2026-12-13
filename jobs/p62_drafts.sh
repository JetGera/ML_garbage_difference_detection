#!/bin/bash
# P62: návrhy masiek predvoleného detektora na 125 fotkách z Valencie (lojony) — prieskum ručnej opravy.
#   tools/draft_masks_external.py; sbatch ~/dp/jobs/p62_drafts.sh
#SBATCH --job-name=p62_drafts
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"
export PYTHONIOENCODING=utf-8
DATA="$PROJECT_DIR/datasets/external/lojony_cig_street/frames"
export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/p16_full_s0_best.pt"

python -u tools/draft_masks_external.py --data "$DATA" --out "$PROJECT_DIR/results/p62_valencia_drafts"
echo "hotovo"
