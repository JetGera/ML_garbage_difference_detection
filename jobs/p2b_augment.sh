#!/bin/bash
# P2b: augmentácie, ktoré boli doteraz úplne vypnuté.
#
# V úplnom zozname parametrov Ultralytics (vidno v logu trénovania) stoja nuly:
#   mixup=0.0, cutmix=0.0, perspective=0.0, flipud=0.0, shear=0.0
# Pri sade 573 dlaždíc je to citeľná rezerva: dát je málo a regularizácia chýba.
#
# Základné nastavenia sú od víťaza P2 (SGD lr 0.01), meníme po jednom parametri,
# aby bol príspevok každého viditeľný osobitne. Po 2 sidy: rozptyl medzi sidmi u nás
# dosahoval 0.05, bez spriemerovania rozdiel nie je vidieť.
#
#   sbatch --array=0-9%3 ~/dp/jobs/p2b_augment.sh

#SBATCH --job-name=p2b_aug
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

DATASET="${1:-tiles_v1_neg}"
EPOCHS="${2:-80}"
I=$SLURM_ARRAY_TASK_ID

# 5 variantov x 2 sidy. Každý pridáva PRESNE JEDNU augmentáciu k báze víťaza.
VARIANTS=(
  "base      --"                      # 0: kontrola, opakovanie víťaza
  "mixup     --mixup 0.15"            # 1: miešanie obrázkov
  "cutmix    --cutmix 0.2"            # 2: vystrihnutie a vloženie fragmentov
  "persp     --perspective 0.0005"    # 3: perspektívne skreslenia
  "flipud    --flipud 0.3"            # 4: zrkadlenie podľa vertikály (snímanie zhora nadol)
)
V_I=$(( I / 2 ))
SEED=$(( I % 2 ))
read -r LABEL EXTRA_FLAG EXTRA_VAL <<< "${VARIANTS[$V_I]}"

EXTRA=""
[ "$EXTRA_FLAG" != "--" ] && EXTRA="$EXTRA_FLAG $EXTRA_VAL"

NAME="p2b_${LABEL}_s${SEED}"
echo "=== variant $LABEL, sid $SEED | dodatočný parameter: ${EXTRA:-žiadny} ==="

python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$PROJECT_DIR/datasets/$DATASET/data.yaml" \
    --weights "$PROJECT_DIR/weights/yolo26m_seg_taco_best.pt" \
    --project "$PROJECT_DIR/results/runs" --name "$NAME" \
    --epochs "$EPOCHS" --batch 16 --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0 \
    --optimizer SGD --lr0 0.01 --seed "$SEED" $EXTRA

BEST="$PROJECT_DIR/results/runs/$NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
    awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "najlepší mAP50(M)=%.4f na epoche %s\n", m, e}' \
        "$PROJECT_DIR/results/runs/$NAME/results.csv"
fi
