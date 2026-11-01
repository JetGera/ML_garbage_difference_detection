#!/bin/bash
# P9: цена перекрытия тайлов — сколько IoU стоит ускорение.
#
# Перекрытие 0.30 даёт 15 тайлов на 12-Мп кадр, и цена инференса линейна в числе
# тайлов. Снижение до 0.15 даёт ~12 тайлов, то есть минус 20 % времени детектора
# без единой новой зависимости. Цена в IoU до сих пор не была измерена — только
# предполагалась. Здесь она измеряется тем же протоколом eval_cv на тех же 52 парах.
#
# Батч тайлов меряется заодно: на H200 памяти вдоволь, но узкое место может быть
# не в ней, а в накладных расходах на запуск ядра.
#
#   sbatch --array=0-4%2 ~/dp/jobs/p9_tiling.sh
#   sbatch --array=0-4%2 ~/dp/jobs/p9_tiling.sh p4_mix_s0_best.pt

#SBATCH --job-name=p9_tile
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
cd "$HOME/dp/projekt"

I="${SLURM_ARRAY_TASK_ID:-0}"
W="${1:-p2_c6_s1_best.pt}"
DATASET_ROOT="$PROJECT_DIR/datasets/Dataset/!masks_for_training"

# Сетка: три перекрытия при штатном батче + два батча при штатном перекрытии.
# Разделено, а не полный крест: перекрытие меняет КАЧЕСТВО и скорость,
# батч — только скорость, их взаимодействие неинтересно.
case $I in
  0) OVERLAP=0.30; BATCH=4;  TAG=ov30_b4 ;;
  1) OVERLAP=0.20; BATCH=4;  TAG=ov20_b4 ;;
  2) OVERLAP=0.15; BATCH=4;  TAG=ov15_b4 ;;
  3) OVERLAP=0.30; BATCH=8;  TAG=ov30_b8 ;;
  4) OVERLAP=0.30; BATCH=12; TAG=ov30_b12 ;;
  *) echo "нет такой задачи"; exit 0 ;;
esac

export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/$W"
export YOLO26_TILE_OVERLAP="$OVERLAP"
export YOLO26_TILE_BATCH="$BATCH"
OUT="$PROJECT_DIR/results/eval_tile_$TAG"

echo "==========================================================="
echo " Job:        ${SLURM_JOB_ID} на $(hostname)"
echo " Веса:       $YOLO26_SEG_WEIGHTS"
echo " Перекрытие: $OVERLAP     Батч тайлов: $BATCH"
echo "==========================================================="

# Проверяем, что переопределение доехало до конфига: молча подхваченное
# значение по умолчанию свело бы весь перебор к пяти одинаковым прогонам.
python - <<'PY'
import sys, os
sys.path.insert(0, ".")
sys.path.insert(0, "launcher")
from method_scripts.yolo26_seg.config import YOLO26_SEG_CONFIG as C
ov, bs = C["tile_overlap_ratio"], C["tile_batch_size"]
print("конфиг видит: перекрытие=%s батч=%s" % (ov, bs))
assert abs(ov - float(os.environ["YOLO26_TILE_OVERLAP"])) < 1e-9, "перекрытие не подхватилось"
assert bs == int(os.environ["YOLO26_TILE_BATCH"]), "батч не подхватился"
print("переопределения применены")
PY

START=$(date +%s)
python -u tools/eval_cv.py \
    --methods yolo26_seg --folds 5 --device auto \
    --dataset-root "$DATASET_ROOT" --out-root "$OUT"
END=$(date +%s)

echo
echo "=== ГОТОВО ($TAG) за $(( (END-START)/60 )) мин ==="
echo
echo "--- чистая скорость пайплайна при тех же настройках ---"
python -u tools/benchmark_pipeline.py \
    --pairs-root "$DATASET_ROOT" --limit 8 --device cuda \
    --method yolo26_seg --no-artifacts 2>&1 \
    | grep -E "^детектор|ИТОГО медиана|ЦЕЛЬ:"
