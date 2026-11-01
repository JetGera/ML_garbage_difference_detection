#!/bin/bash
# P33: prepočet IoU (ako P31) po zmene postprocesu masiek 26.–27.10.2026 (merge_touching,
# merge_touching_rescue, tile_mask_union, oprava o jeden pixel v _refine_one). P31 nižšie
# vysvetľuje výber modelov; postup je rovnaký, mení sa len kód.
#
# Dva dôvody naraz:
#  1. maska scény 43 bola vymenená (P30) — páry 43 a 43#2 dávali IoU 0;
#  2. runner yolo26_seg zapisoval masky do `results/yolo26_seg/<sekunda>__<pár>`: súbežné
#     úlohy, ktoré v tej istej sekunde spracovali ten istý pár, si masky prepísali a eval_cv
#     prečítal masku iného modelu. V P30 (štyri úlohy naraz) to postihlo páry 1, 10, 11, 13–18.
#     Runner teraz pridáva mikrosekundy a PID. Tento beh je preto čistý aj pri súbežnosti.
#
# Porovnanie po pároch so starými výsledkami ukáže, ktoré staršie čísla boli kontaminované:
# rozdiel mimo 43 / 43#2 = stará hodnota bola zlá.
#
#   sbatch --array=0-23%4 ~/dp/jobs/p33_eval_pp.sh

#SBATCH --job-name=p33_eval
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
JOBS=(
  "p4mix0_new|$W/p4_mix_s0_best.pt|new"
  "p16full0_new|$W/p16_full_s0_best.pt|new"
  "orig_old|$W/yolo26m_seg_custom_best.pt|old"
  "orig_new|$W/yolo26m_seg_custom_best.pt|new"
  "p24f0_new|$W/p24_cv_fold0_mix_s0_best.pt|new"
  "p24f1_new|$W/p24_cv_fold1_mix_s0_best.pt|new"
  "p24f2_new|$W/p24_cv_fold2_mix_s0_best.pt|new"
  "p24f3_new|$W/p24_cv_fold3_mix_s1_best.pt|new"
  "p24f4_new|$W/p24_cv_fold4_mix_s0_best.pt|new"
  "p26f0_old|$W/p26_origcv_fold0_s0_best.pt|old"
  "p26f1_old|$W/p26_origcv_fold1_s0_best.pt|old"
  "p26f2_old|$W/p26_origcv_fold2_s0_best.pt|old"
  "p26f3_old|$W/p26_origcv_fold3_s0_best.pt|old"
  "p26f4_old|$W/p26_origcv_fold4_s0_best.pt|old"
  "p26f0_new|$W/p26_origcv_fold0_s0_best.pt|new"
  "p26f1_new|$W/p26_origcv_fold1_s0_best.pt|new"
  "p26f2_new|$W/p26_origcv_fold2_s0_best.pt|new"
  "p26f3_new|$W/p26_origcv_fold3_s0_best.pt|new"
  "p26f4_new|$W/p26_origcv_fold4_s0_best.pt|new"
  "p27f0_new|$W/p27_cv_fold0_p16full_s1_best.pt|new"
  "p27f1_new|$W/p27_cv_fold1_p16full_s2_best.pt|new"
  "p27f2_new|$W/p27_cv_fold2_p16full_s0_best.pt|new"
  "p27f3_new|$W/p27_cv_fold3_p16full_s0_best.pt|new"
  "p27f4_new|$W/p27_cv_fold4_p16full_s0_best.pt|new"
)
IFS="|" read -r TAG WEIGHTS FILTERS <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
if [ "$FILTERS" = old ]; then export YOLO26_HUGE_FILTER=1 YOLO26_LARGE_BLOB_FILTERS=1
else export YOLO26_HUGE_FILTER=0 YOLO26_LARGE_BLOB_FILTERS=0; fi
export YOLO26_SEG_WEIGHTS="$WEIGHTS"
echo "=== $TAG | $WEIGHTS | filtre $FILTERS | $(hostname) ==="
grep -q 'getpid' launcher/method_scripts/yolo26_seg/runner.py || { echo "CHYBA: runner bez opravy priečinkov"; exit 1; }
md5sum "$PROJECT_DIR/datasets/Dataset/!masks_for_training/43/"mask*.png

python -u tools/eval_cv.py --methods yolo26_seg --folds 5 --device auto \
    --dataset-root "$PROJECT_DIR/datasets/Dataset/!masks_for_training" \
    --out-root "$PROJECT_DIR/results/eval_p33_$TAG"
