#!/bin/bash
# P35: pôvodný model (hotový + 5 foldov P26) s CELÝM svojím pôvodným postprocesom.
# Po zmene 26.–27.10.2026 (zlučovanie úlomkov a pod., predvolene zapnuté) by pôvodný model
# so svojimi starými filtrami dostal aj nové zlučovanie — zlúčené masky potom zahodí starý
# filter „obrovských" masiek (P33: 0.398 → 0.388, jedna scéna −0.44). Férová základná čiara
# je pôvodný model s postprocesom, pre ktorý bol ladený. Oprava o jeden pixel sa vypnúť nedá.
#
#   sbatch --array=0-5%2 ~/dp/jobs/p35_orig_oldpp.sh

#SBATCH --job-name=p35_oldpp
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
  "orig_oldpp|$W/yolo26m_seg_custom_best.pt|oldpp"
  "p26f0_oldpp|$W/p26_origcv_fold0_s0_best.pt|oldpp"
  "p26f1_oldpp|$W/p26_origcv_fold1_s0_best.pt|oldpp"
  "p26f2_oldpp|$W/p26_origcv_fold2_s0_best.pt|oldpp"
  "p26f3_oldpp|$W/p26_origcv_fold3_s0_best.pt|oldpp"
  "p26f4_oldpp|$W/p26_origcv_fold4_s0_best.pt|oldpp"
)
IFS="|" read -r TAG WEIGHTS FILTERS <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
# oldpp = celý pôvodný postproces pôvodného modelu: staré filtre a bez zlučovania úlomkov
if [ "$FILTERS" = oldpp ]; then export YOLO26_HUGE_FILTER=1 YOLO26_LARGE_BLOB_FILTERS=1 YOLO26_MERGE_TOUCHING=0 YOLO26_MERGE_TOUCHING_RESCUE=0 YOLO26_TILE_MASK_UNION=0
else export YOLO26_HUGE_FILTER=0 YOLO26_LARGE_BLOB_FILTERS=0; fi
export YOLO26_SEG_WEIGHTS="$WEIGHTS"
echo "=== $TAG | $WEIGHTS | filtre $FILTERS | $(hostname) ==="
grep -q 'getpid' launcher/method_scripts/yolo26_seg/runner.py || { echo "CHYBA: runner bez opravy priečinkov"; exit 1; }
md5sum "$PROJECT_DIR/datasets/Dataset/!masks_for_training/43/"mask*.png

python -u tools/eval_cv.py --methods yolo26_seg --folds 5 --device auto \
    --dataset-root "$PROJECT_DIR/datasets/Dataset/!masks_for_training" \
    --out-root "$PROJECT_DIR/results/eval_p35_$TAG"
