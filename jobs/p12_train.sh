#!/bin/bash
# P12, шаг 2: дообучение на исправленном наборе тайлов (55 сцен вместо 52).
#
# Настройки — победителя P2 (SGD lr 0.01) на модели l, как в P4. Отличие от
# p4_ours_only ровно одно: набор tiles_v2_neg вместо tiles_v1_neg. Два сида,
# потому что одиночный прогон при разбросе 0.05-0.24 по IoU ничего не доказывает.
#
#   sbatch --array=0-1%2 ~/dp/jobs/p12_train.sh

#SBATCH --job-name=p12_train
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

SEED="${SLURM_ARRAY_TASK_ID:-0}"
DATA="$PROJECT_DIR/datasets/tiles_v2_neg/data.yaml"
RUNS="$PROJECT_DIR/results/runs"
NAME="p12_v2_s${SEED}"

[ -f "$DATA" ] || { echo "ОШИБКА: нет $DATA — сначала p12_tiles.sh"; exit 1; }
echo "=== $NAME | набор: $DATA ==="

python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$DATA" \
    --weights "$PROJECT_DIR/weights/yolo26l-seg.pt" \
    --model "$PROJECT_DIR/weights/yolo26l-seg.pt" \
    --project "$RUNS" --name "$NAME" \
    --epochs 80 --batch 16 --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0 \
    --optimizer SGD --lr0 0.01 --seed "$SEED"

BEST="$RUNS/$NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
    awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "лучший mAP50(M)=%.4f на эпохе %s\n", m, e}' \
        "$RUNS/$NAME/results.csv"
fi
