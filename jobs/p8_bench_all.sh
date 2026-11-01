#!/bin/bash
# P8: замер скорости всех кандидатов одним прогоном — таблица для главы об оптимизации.
#
# Меряется ПОЛНЫЙ пайплайн на тяжёлых сценах (сторона >= 1600, тайлинг включается),
# в двух режимах: как сейчас и без записи артефактов (запись стоит ~1.3 с на пару
# и нужна только eval_cv, приложению — нет).
#
# Целевая площадка для «<= 3 с» — кластер (H200), не ноутбук: на ноутбуке пайплайн
# нужен демонстрационно, там приоритет качество.
#
#   sbatch ~/dp/jobs/p8_bench_all.sh
#   sbatch ~/dp/jobs/p8_bench_all.sh 6      # меньше пар, быстрее

#SBATCH --job-name=p8_bench
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"

N="${1:-8}"
D="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
export EFFICIENTNET_CLS_WEIGHTS="$PROJECT_DIR/weights/efficientnet_best.pt"

# Кандидаты: исходный, вчерашний победитель, победитель перебора, устойчивый вариант.
CANDIDATES="p4_mix_s0_best.pt p16_full_s0_best.pt"

echo "###########################################################"
echo "#  ЗАМЕР СКОРОСТИ ВСЕХ КАНДИДАТОВ, H200, $N тяжёлых пар"
echo "###########################################################"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo

for W in $CANDIDATES; do
    P="$PROJECT_DIR/weights/$W"
    if [ ! -f "$P" ]; then
        echo "--- $W: файла нет, пропуск"
        continue
    fi
    export YOLO26_SEG_WEIGHTS="$P"
    for METHOD in yolo26_seg hybrid; do
        for MODE in "" "--no-artifacts"; do
            LABEL="$W | $METHOD | $([ -z "$MODE" ] && echo "с записью" || echo "без записи")"
            echo "=========================================================="
            echo "  $LABEL"
            echo "=========================================================="
            python -u tools/benchmark_pipeline.py \
                --pairs-root "$D" --limit "$N" --device cuda \
                --method "$METHOD" $MODE 2>&1 \
                | grep -E "^относимость|^совпадение|^детектор|^вердикт|ИТОГО медиана|минимум|максимум|ЦЕЛЬ:" \
                | sed "s|^|    |"
            echo
        done
    done
done

echo "###########################################################"
echo "#  Сводку собрать из строк «ИТОГО медиана» выше"
echo "###########################################################"
