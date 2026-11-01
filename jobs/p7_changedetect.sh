#!/bin/bash
# P7: переобучение методов сравнения на наших данных.
#
# Зачем, если их качество заведомо ниже (IoU 0.220 и 0.087 против 0.593 у детектора):
# глава о сравнении методов требует РАВНЫХ УСЛОВИЙ. Сейчас детектор обучен на наших
# 573 тайлах, а change-detection — на чужих чекпоинтах. Сравнивать так нечестно,
# и рецензент это заметит первым делом.
#
# Параметры увеличены против прежних: batch 2 -> 8 и image-size 448 -> 640,
# на H200 памяти достаточно, а прежние значения были подогнаны под 8 ГБ ноутбука.
#
#   sbatch --array=0-3%2 ~/dp/jobs/p7_changedetect.sh

#SBATCH --job-name=p7_cd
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
cd "$HOME/dp/projekt"

I=$SLURM_ARRAY_TASK_ID
D="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
OUT="$PROJECT_DIR/results/runs_cd"
CD_PAIRS="$PROJECT_DIR/datasets/cd_pairs"
mkdir -p "$OUT"

# 2 метода x 2 конфигурации (прежняя и увеличенная).
case $I in
  0) M=changeformer; NAME=cf_base; ARGS="--image-size 448 --batch-size 2 --epochs 24" ;;
  1) M=changeformer; NAME=cf_big;  ARGS="--image-size 640 --batch-size 8 --epochs 60" ;;
  2) M=siamese;      NAME=su_base; ARGS="--image-size 448 --batch-size 2 --epochs 24" ;;
  3) M=siamese;      NAME=su_big;  ARGS="--image-size 640 --batch-size 8 --epochs 60" ;;
  *) echo "нет такой задачи"; exit 0 ;;
esac

echo "=== $M / $NAME: $ARGS ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Методы берут данные по-разному: changeformer сканирует папки сцен напрямую,
# siamese читает подготовленный index.csv с вырезанными парами (локально это 443 МБ).
# Пары собираем на кластере, а не передаём по сети.
if [ "$M" = "siamese" ]; then
    if [ ! -f "$CD_PAIRS/index.csv" ]; then
        echo "--- собираю пары для siamese (index.csv отсутствует) ---"
        python -u "$HOME/dp/projekt/tools/build_custom_cd_pairs.py" \
            --src-root "$D" --out-root "$CD_PAIRS" --train 0.8 --val 0.1
    fi
    if [ ! -f "$CD_PAIRS/index.csv" ]; then
        echo "ОШИБКА: index.csv не собрался"
        exit 1
    fi
    wc -l < "$CD_PAIRS/index.csv" | xargs echo "строк в index.csv:"
    SCRIPT=launcher/train_siamese_unet_cd.py
    DATA_ARG="--index-csv $CD_PAIRS/index.csv"
else
    SCRIPT=launcher/train_changeformer_cd.py
    DATA_ARG="--dataset-root $D"
fi

if [ ! -f "$SCRIPT" ]; then
    echo "ОШИБКА: нет $SCRIPT"
    exit 1
fi

START=$(date +%s)
python -u "$SCRIPT" $DATA_ARG --output-root "$OUT" --run-name "$NAME" $ARGS 2>&1 | tail -60
END=$(date +%s)

echo
echo "=== ГОТОВО за $(( (END-START)/60 )) мин ==="
find "$OUT/$NAME" -name "*.pt" -newermt "-5 hours" 2>/dev/null | head -3
