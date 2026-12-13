#!/bin/bash
# P1, krok 2: dlaždicové dotrénovanie YOLO26m-seg nad TACO checkpointom.
#
# Cieľ behu — prekonať IoU 0.334. Dôvod, prečo je prvý v rade:
# trénovanie a inferencia bežali v rôznej mierke, preto 13 z 23 chýb
# hybridu (57%) sú scény, kde detektor na "pred" nenašiel nič.
#
#   sbatch ~/dp/jobs/p1_train.sh tiles_v1     p1_tiles_base
#   sbatch ~/dp/jobs/p1_train.sh tiles_v1_neg p1_tiles_neg  [epoch] [batch]
#
# Argumenty sú pozičné, nie cez --export: SLURM na PERUN odpovedá na --export=ALL,VAR=...
# stavom "user env retrieval failed requeued held" a úloha sa nespustí.

#SBATCH --job-name=p1_train
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base

DATASET="${1:-tiles_v1}"
RUN_NAME="${2:-p1_tiles_base}"
EPOCHS="${3:-80}"
BATCH="${4:-16}"

DATA="$PROJECT_DIR/datasets/$DATASET/data.yaml"
WEIGHTS="$PROJECT_DIR/weights/yolo26m_seg_taco_best.pt"
RUNS="$PROJECT_DIR/results/runs"

echo "==========================================================="
echo " Job:     $SLURM_JOB_ID na $(hostname)"
echo " Dataset: $DATA"
echo " Váhy:    $WEIGHTS"
echo " Beh:     $RUN_NAME | epoch $EPOCHS | batch $BATCH | workers $SLURM_CPUS_PER_TASK"
echo "==========================================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

[ -f "$DATA" ] || { echo "CHYBA: chýba $DATA — najprv p1_tiles.sh"; exit 1; }
[ -f "$WEIGHTS" ] || { echo "CHYBA: chýba $WEIGHTS"; exit 1; }
echo "dlaždíc train: $(ls "$PROJECT_DIR/datasets/$DATASET/images/train" | wc -l), val: $(ls "$PROJECT_DIR/datasets/$DATASET/images/val" | wc -l)"
echo

START=$(date +%s)

python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$DATA" \
    --weights "$WEIGHTS" \
    --project "$RUNS" \
    --name "$RUN_NAME" \
    --epochs "$EPOCHS" \
    --batch "$BATCH" \
    --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" \
    --device 0

END=$(date +%s)
echo
echo "=== HOTOVO za $(( (END-START)/60 )) min $(( (END-START)%60 )) s ==="
BEST="$RUNS/$RUN_NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    ls -lh "$BEST"
    # Kópia vo weights/ pod zrozumiteľným názvom — odtiaľ ju sťahovať na lokálny stroj.
    cp "$BEST" "$PROJECT_DIR/weights/${RUN_NAME}_best.pt"
    echo "skopírované: $PROJECT_DIR/weights/${RUN_NAME}_best.pt"
    echo
    echo "--- metriky poslednej epochy ---"
    tail -2 "$RUNS/$RUN_NAME/results.csv" 2>/dev/null || echo "results.csv sa nenašiel"
else
    echo "POZOR: best.pt sa nevytvoril, pozri log vyššie"
fi
