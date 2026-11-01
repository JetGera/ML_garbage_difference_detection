#!/bin/bash
# P17: размер `m` + внешние данные — комбинация двух единственных выводов,
# переживших проверку четырьмя сидами.
#
# Что выдержало проверку, а что нет:
#   ВЫДЕРЖАЛО — при 4 сидах `m` лучший и самый устойчивый размер
#               (0.5852 ±0.054 против 0.4687 ±0.236 у `l`).
#   НЕ ВЫДЕРЖАЛО — «DWSD снижает разброс в 10 раз». Это измерялось на двух сидах
#               модели `l` (разброс 0.004). При четырёх сидах той же идеи на
#               исправленных данных (P13) разброс 0.077, а среднее 0.5661 —
#               хуже, чем у `m` вообще без внешних данных.
#
# Все прогоны с DWSD до сих пор шли на модели `l`, то есть эффект данных мерился
# на самом неустойчивом размере. Здесь внешние данные проверяются на `m`, где
# шум обучения втрое меньше и разницу вообще можно увидеть.
#
# Четыре сида обязательны: два сида в этом проекте давали ложный ответ трижды.
#
#   sbatch --array=0-3%2 ~/dp/jobs/p17_m_mix.sh

#SBATCH --job-name=p17_m
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

SEED="${SLURM_ARRAY_TASK_ID:-0}"
MIX="$PROJECT_DIR/datasets/mix_v2_dwsd"
RUNS="$PROJECT_DIR/results/runs"
NAME="p17_m_s${SEED}"

[ -f "$MIX/data.yaml" ] || { echo "ОШИБКА: нет $MIX/data.yaml (собирается в p13_mix_v2.sh)"; exit 1; }

# Стартовые веса — наш дообученный на TACO чекпоинт размера m, как в P2/P3.
# Это даёт `m` ту же фору, что и в сравнении размеров, поэтому числа сравнимы.
START="$PROJECT_DIR/weights/yolo26m_seg_taco_best.pt"
[ -f "$START" ] || START="$PROJECT_DIR/weights/yolo26m-seg.pt"

echo "=== $NAME | набор: $MIX/data.yaml | старт: $(basename "$START") ==="
python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$MIX/data.yaml" \
    --weights "$START" --model "$START" \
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
