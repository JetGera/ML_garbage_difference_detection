#!/bin/bash
# P1, шаг 2: тайловое дообучение YOLO26m-seg поверх TACO-чекпоинта.
#
# Цель прогона — побить IoU 0.334. Причина, по которой он первый в очереди:
# обучение и инференс работали в разном масштабе, из-за чего 13 из 23 промахов
# гибрида (57%) — сцены, где детектор на "до" не находил ничего.
#
#   sbatch ~/dp/jobs/p1_train.sh tiles_v1     p1_tiles_base
#   sbatch ~/dp/jobs/p1_train.sh tiles_v1_neg p1_tiles_neg  [эпох] [batch]
#
# Аргументы позиционные, а не через --export: SLURM на PERUN отвечает на --export=ALL,VAR=...
# состоянием "user env retrieval failed requeued held" и задача не стартует.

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
echo " Job:     $SLURM_JOB_ID на $(hostname)"
echo " Датасет: $DATA"
echo " Веса:    $WEIGHTS"
echo " Прогон:  $RUN_NAME | эпох $EPOCHS | batch $BATCH | workers $SLURM_CPUS_PER_TASK"
echo "==========================================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

[ -f "$DATA" ] || { echo "ОШИБКА: нет $DATA — сначала p1_tiles.sh"; exit 1; }
[ -f "$WEIGHTS" ] || { echo "ОШИБКА: нет $WEIGHTS"; exit 1; }
echo "тайлов train: $(ls "$PROJECT_DIR/datasets/$DATASET/images/train" | wc -l), val: $(ls "$PROJECT_DIR/datasets/$DATASET/images/val" | wc -l)"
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
echo "=== ГОТОВО за $(( (END-START)/60 )) мин $(( (END-START)%60 )) с ==="
BEST="$RUNS/$RUN_NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    ls -lh "$BEST"
    # Копия в weights/ под понятным именем — оттуда её забирать на локальную машину.
    cp "$BEST" "$PROJECT_DIR/weights/${RUN_NAME}_best.pt"
    echo "скопировано: $PROJECT_DIR/weights/${RUN_NAME}_best.pt"
    echo
    echo "--- метрики последней эпохи ---"
    tail -2 "$RUNS/$RUN_NAME/results.csv" 2>/dev/null || echo "results.csv не найден"
else
    echo "ВНИМАНИЕ: best.pt не создан, смотри лог выше"
fi
