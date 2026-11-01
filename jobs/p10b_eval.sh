#!/bin/bash
# P10b: оценка всех весов P10 на 55 полных сценах.
#
# Валидационный mAP50 для отбора не годится — доказано дважды: корреляция с итоговым
# IoU 0.195, а P17 показал самую тесную валидацию (разброс 0.027) и хвост рейтинга
# по IoU (разброс 0.130). Поэтому каждый прогон меряется eval_cv отдельно.
#
# Главный вопрос P10 — не среднее, а РАЗБРОС между сидами. Ответ даёт только
# полный набор из четырёх сидов на вариант.
#
#   sbatch --array=0-15%4 ~/dp/jobs/p10b_eval.sh

#SBATCH --job-name=p10b_eval
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"
cd "$HOME/dp/projekt"

COUNTS=(0 100 200 400)
CFG_I=$(( SLURM_ARRAY_TASK_ID % 4 ))
SEED=$(( SLURM_ARRAY_TASK_ID / 4 ))
COUNT="${COUNTS[$CFG_I]}"

NAME="p10_synth${COUNT}_s${SEED}"
TAG="${NAME}_v55"
export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/${NAME}_best.pt"

if [ ! -f "$YOLO26_SEG_WEIGHTS" ]; then
    echo "ПРОПУСК: нет $YOLO26_SEG_WEIGHTS (прогон обучения не дошёл до конца)"
    exit 0
fi

echo "=== $TAG ==="
python -u tools/eval_cv.py --methods yolo26_seg --folds 5 --device auto \
    --dataset-root "$PROJECT_DIR/datasets/Dataset/!masks_for_training" \
    --out-root "$PROJECT_DIR/results/eval_$TAG"
