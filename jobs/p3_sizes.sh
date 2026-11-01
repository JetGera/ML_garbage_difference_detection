#!/bin/bash
# P3: сравнение размеров модели m / l / x на лучших настройках из P2.
#
# Раньше этот эксперимент считался невыполнимым: на RTX 4060 (8 ГБ) модель x
# обучалась только с batch 2 при 91 % занятой памяти и была в 2.2 раза медленнее
# на инференсе. На H200 (141 ГБ) ограничение снято полностью.
#
# Настройки взяты от победителя P2 (SGD lr 0.01) — переносим их на другие размеры,
# а не перебираем заново: сначала надо понять, даёт ли размер что-то вообще.
#
# 3 размера x 2 сида = 6 прогонов, %3 чтобы оставить слот под другие задачи.
#
#   sbatch --array=0-5%3 ~/dp/jobs/p3_sizes.sh
#   sbatch --array=0-5%3 ~/dp/jobs/p3_sizes.sh tiles_v1_neg 80 AdamW 0.002

#SBATCH --job-name=p3_sizes
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

DATASET="${1:-tiles_v1_neg}"
EPOCHS="${2:-80}"
OPT="${3:-SGD}"
LR="${4:-0.01}"
I=$SLURM_ARRAY_TASK_ID

SIZES=(m l x)
SIZE_I=$(( I / 2 ))
SEED=$(( I % 2 ))
SZ="${SIZES[$SIZE_I]}"

# Батч под размер: у H200 141 ГБ, но x тяжелее втрое по параметрам (70.7M против 27.1M).
case "$SZ" in
    m) BATCH=16 ;;
    l) BATCH=16 ;;
    x) BATCH=8  ;;
esac

# Для m стартуем с дообученного TACO-чекпоинта (как в P1/P2).
# Для l и x такого чекпоинта нет — берём базовые веса Ultralytics.
if [ "$SZ" = "m" ]; then
    WEIGHTS="$PROJECT_DIR/weights/yolo26m_seg_taco_best.pt"
    MODEL_ARG=""
else
    WEIGHTS="$PROJECT_DIR/weights/yolo26${SZ}-seg.pt"
    MODEL_ARG="--model $PROJECT_DIR/weights/yolo26${SZ}-seg.pt"
fi

NAME="p3_${SZ}_s${SEED}"
echo "==========================================================="
echo " array $I -> размер $SZ, сид $SEED, batch $BATCH"
echo " optimizer=$OPT lr0=$LR epochs=$EPOCHS"
echo " старт с: $WEIGHTS"
echo " прогон: $NAME"
echo "==========================================================="
[ -f "$WEIGHTS" ] || { echo "ОШИБКА: нет $WEIGHTS"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

START=$(date +%s)
python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$PROJECT_DIR/datasets/$DATASET/data.yaml" \
    --weights "$WEIGHTS" $MODEL_ARG \
    --project "$PROJECT_DIR/results/runs" --name "$NAME" \
    --epochs "$EPOCHS" --batch "$BATCH" --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0 \
    --optimizer "$OPT" --lr0 "$LR" --seed "$SEED"
END=$(date +%s)

echo
echo "=== ГОТОВО за $(( (END-START)/60 )) мин ==="
BEST="$PROJECT_DIR/results/runs/$NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
    ls -lh "$PROJECT_DIR/weights/${NAME}_best.pt" | awk '{print "  веса:", $5, $9}'
    awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "  лучший mAP50(M)=%.4f на эпохе %s\n", m, e}' \
        "$PROJECT_DIR/results/runs/$NAME/results.csv"
fi
