#!/bin/bash
# P2, krok 2: vyhodnotenie všetkých váh z prehľadávania na celých scénach (metrika č. 1 — zhoda masiek).
#
# Poľom, lebo na PERUN je limit 4 uzly; %4 drží presne štyri v behu.
# Index poľa -> súbor váh zo zoradeného zoznamu p2_c*_best.pt.
#
#   sbatch --array=0-15%4 ~/dp/jobs/p2_eval_all.sh

#SBATCH --job-name=p2_eval
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

mapfile -t WEIGHTS < <(ls -1 "$PROJECT_DIR"/weights/p2_c*_best.pt 2>/dev/null | xargs -n1 basename | sort)
N=${#WEIGHTS[@]}
I=$SLURM_ARRAY_TASK_ID
if [ "$I" -ge "$N" ]; then
    echo "úloha $I: váh je spolu $N, preskakujem"
    exit 0
fi
W="${WEIGHTS[$I]}"
TAG="${W%_best.pt}"

echo "=== vyhodnotenie $W (úloha $I z $N) ==="
export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/$W"
[ -f "$YOLO26_SEG_WEIGHTS" ] || { echo "chýba súbor váh"; exit 1; }

python -u "$HOME/dp/projekt/tools/eval_cv.py" \
    --methods yolo26_seg --folds 5 --device cuda \
    --dataset-root "$PROJECT_DIR/datasets/Dataset/!masks_for_training" \
    --out-root "$PROJECT_DIR/results/eval_$TAG"

echo
grep -h "yolo26_seg:" /dev/null 2>/dev/null || true
echo "=== SÚHRN $W ==="
