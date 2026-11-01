#!/bin/bash
# P30: prepočet IoU po oprave masiek scény 43 (25.10.2026).
#
# V priečinku 43 boli `mask 1.png` a `mask 2.png` vymenené: maska k „before 1" ležala
# pri „before 2" a naopak. Páry 43 a 43#2 preto dávali IoU 0 všetkým modelom a každý
# priemer cez 55 párov bol o ne nižší. Súbory sú prehodené (lokálne aj na klastri);
# tu sa znova ohodnotia všetky modely, z ktorých sa berú čísla do práce: tri hotové
# modely zmrazenej tabuľky a modely foldu 2 troch krížových validácií (scéna 43 je vo
# folde 2, ostatné foldy ju nehodnotia). Ostatných 53 párov musí vyjsť rovnako — je to
# zároveň kontrola, že sa medzičasom nezmenil kód.
#
#   sbatch --array=0-7%4 ~/dp/jobs/p30_mask43_fix.sh

#SBATCH --job-name=p30_m43
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"

W="$PROJECT_DIR/weights"
# tag | váhy | filtre (old = pôvodné „obrovské" a veľké bloby zapnuté, new = zmrazené)
JOBS=(
  "p4mix0_new|$W/p4_mix_s0_best.pt|new"
  "p16full0_new|$W/p16_full_s0_best.pt|new"
  "orig_old|$W/yolo26m_seg_custom_best.pt|old"
  "orig_new|$W/yolo26m_seg_custom_best.pt|new"
  "p24f2_new|$W/p24_cv_fold2_mix_s0_best.pt|new"
  "p26f2_old|$W/p26_origcv_fold2_s0_best.pt|old"
  "p26f2_new|$W/p26_origcv_fold2_s0_best.pt|new"
  "p27f2_new|$W/p27_cv_fold2_p16full_s0_best.pt|new"
)
IFS="|" read -r TAG WEIGHTS FILTERS <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
if [ "$FILTERS" = old ]; then export YOLO26_HUGE_FILTER=1 YOLO26_LARGE_BLOB_FILTERS=1
else export YOLO26_HUGE_FILTER=0 YOLO26_LARGE_BLOB_FILTERS=0; fi
export YOLO26_SEG_WEIGHTS="$WEIGHTS"
echo "=== $TAG | $WEIGHTS | filtre $FILTERS | $(hostname) ==="
md5sum "$PROJECT_DIR/datasets/Dataset/!masks_for_training/43/"mask*.png

python -u tools/eval_cv.py --methods yolo26_seg --folds 5 --device auto \
    --dataset-root "$PROJECT_DIR/datasets/Dataset/!masks_for_training" \
    --out-root "$PROJECT_DIR/results/eval_p30_$TAG"
