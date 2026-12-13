#!/bin/bash
# P12, krok 2: dotrénovanie na opravenej sade dlaždíc (55 scén namiesto 52).
#
# Nastavenia — víťaza P2 (SGD lr 0.01) na modeli l, ako v P4. Rozdiel oproti
# p4_ours_only je presne jeden: sada tiles_v2_neg namiesto tiles_v1_neg. Dva sidy,
# lebo jednotlivý beh pri rozptyle 0.05-0.24 podľa IoU nič nedokazuje.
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

[ -f "$DATA" ] || { echo "CHYBA: chýba $DATA — najprv p12_tiles.sh"; exit 1; }
echo "=== $NAME | sada: $DATA ==="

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
    awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "najlepší mAP50(M)=%.4f na epoche %s\n", m, e}' \
        "$RUNS/$NAME/results.csv"
fi
