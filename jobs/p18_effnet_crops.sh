#!/bin/bash
# P18: сколько кропов EfficientNet действительно влияет на вердикт.
#
# Сейчас сеть прогоняется до 15 раз в 4 масштабах на КАЖДЫЙ снимок — до 30 прогонов
# на пару, вторая по величине статья расхода после детектора. Вопрос из плана P0
# («посчитать, сколько кропов влияет на вердикт») до сих пор не был измерен.
#
# Повод сомневаться конкретный: подбор весов фьюжна для семи разных детекторов
# дважды поставил весу сигнала `dirty` ноль, то есть вердикт обходился без него.
# Если и урезанный набор кропов даёт ту же сбалансированную точность, это прямая
# экономия времени на ноутбуке, где пайплайн идёт 7.9 с.
#
# Только %1: hybrid_check пишет кэш сигналов в общий файл, и параллельные
# задачи затёрли бы друг друга.
#   sbatch --array=0-3%1 ~/dp/jobs/p18_effnet_crops.sh

#SBATCH --job-name=p18_crops
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"

I="${SLURM_ARRAY_TASK_ID:-0}"
W="${1:-p4_mix_s0_best.pt}"

# Сетка идёт от штатной настройки вниз: сперва меньше кропов при тех же масштабах,
# потом меньше масштабов. Так видно, что именно даёт вклад — количество или разнообразие.
case $I in
  0) COUNT=15; SCALES="0.22,0.34,0.48,0.64"; TAG=c15_s4 ;;   # штатно, контроль
  1) COUNT=6;  SCALES="0.22,0.34,0.48,0.64"; TAG=c6_s4  ;;
  2) COUNT=15; SCALES="0.34,0.64";           TAG=c15_s2 ;;
  3) COUNT=4;  SCALES="0.48";                TAG=c4_s1  ;;   # минимум
  *) echo "нет такой задачи"; exit 0 ;;
esac

export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/$W"
export EFFICIENTNET_CLS_WEIGHTS="$PROJECT_DIR/weights/efficientnet_best.pt"
export EFFNET_CROP_MAX_COUNT="$COUNT"
export EFFNET_CROP_SCALES="$SCALES"

echo "==========================================================="
echo " Кропов: $COUNT   Масштабы: $SCALES   Тег: $TAG"
echo "==========================================================="

# Проверяем, что переопределения доехали: молча взятые значения по умолчанию
# свели бы весь перебор к четырём одинаковым прогонам.
python - <<'PY'
import os, sys
sys.path.insert(0, "."); sys.path.insert(0, "launcher")
from method_scripts.efficientnet_cls import EFFICIENTNET_CLS_CONFIG as C
n, sc = C["score_crop_max_count"], tuple(C["score_crop_scales"])
print("конфиг видит: кропов=%s масштабы=%s" % (n, sc))
assert n == int(os.environ["EFFNET_CROP_MAX_COUNT"]), "кропы не подхватились"
want = tuple(float(v) for v in os.environ["EFFNET_CROP_SCALES"].split(","))
assert sc == want, "масштабы не подхватились"
print("переопределения применены")
PY

echo
echo "--- скорость гибрида ---"
python -u tools/benchmark_pipeline.py \
    --pairs-root "$PROJECT_DIR/datasets/Dataset/!masks_for_training" \
    --limit 8 --device cuda --method hybrid --no-artifacts 2>&1 \
    | grep -E "^детектор|^вердикт|ИТОГО медиана|ЦЕЛЬ:"

echo
echo "--- качество вердикта ---"
# Переопределения кропов уходят в подпроцесс через окружение.
#
# Полный вывод сохраняем в файл и только ПОТОМ фильтруем. Первый прогон 21.09.2026
# отправлял stderr прямо в grep, и когда hybrid_check упал на первой же строке
# (необъявленная SLURM_JOB_ID), сообщение об ошибке было отфильтровано — раздел
# «качество вердикта» вышел просто пустым, без единого признака сбоя.
RAW="$HOME/dp/jobs/logs/p18_hybrid_${TAG}.log"
if bash "$HOME/dp/jobs/hybrid_check.sh" "$W" "crops_$TAG" > "$RAW" 2>&1; then
    grep -E "full hybrid|Best weights|Current shipped|cleaned n=|извлечение заняло" "$RAW" \
        || { echo "hybrid_check отработал, но искомых строк нет — хвост лога:"; tail -15 "$RAW"; }
else
    CODE=$?
    echo "ОШИБКА: hybrid_check завершился с кодом $CODE — хвост лога:"
    tail -20 "$RAW"
fi
