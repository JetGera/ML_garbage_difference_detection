#!/bin/bash
# P15, шаг 1: скачивание и конвертация BePLi v2 — самый крупный оставшийся набор.
#
# 3722 изображения и 118 572 маски против 3813 объектов у DWSD, то есть в 31 раз
# больше размеченных объектов. Домен — пляж: грунт вместо асфальта, но геометрия
# съёмки (с руки, сверху вниз на землю) и морфология объектов те же.
#
# ⚠️ ЛИЦЕНЗИЯ CC BY-NC-SA 4.0 — некоммерческая с наследованием, в отличие от
# DWSD (CC BY 4.0). Веса, обученные с этими данными, наследуют притязание на
# некоммерческое использование. Для дипломной работы это допустимо при указании
# источника; для коммерческого развёртывания приложения — нет. Поэтому обучение
# на BePLi ведётся ОТДЕЛЬНОЙ веткой, а не подмешивается в основные веса, пока
# решение о коммерческом использовании не принято.
#
# Источник: SEANOE, DOI 10.17882/96963
#
# CPU-задача: качать и конвертировать на GPU-узле незачем.
#
#   sbatch ~/dp/jobs/p15_bepli.sh
#   sbatch ~/dp/jobs/p15_bepli.sh 200      # быстрая проверка конвертера

#SBATCH --job-name=p15_bepli
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --account=perun26011508
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

MAX_IMAGES="${1:-}"
URL="https://www.seanoe.org/data/00858/96963/data/106157.tar.gz"
RAW="$PROJECT_DIR/datasets/external/BePLi"
OUT="$PROJECT_DIR/datasets/external/bepli_yolo"
ARCHIVE="$RAW/106157.tar.gz"

mkdir -p "$RAW"
df -h "$PROJECT_DIR" | tail -1

if [ ! -f "$ARCHIVE" ]; then
    echo "=== скачивание (~8 ГБ) ==="
    # -C - продолжает прерванную загрузку: 8 ГБ по одному заходу может не пройти.
    curl -L -C - --retry 5 --retry-delay 10 -o "$ARCHIVE" "$URL"
else
    echo "архив уже есть: $(du -h "$ARCHIVE" | cut -f1)"
fi
ls -la "$ARCHIVE"

if [ ! -d "$RAW/extracted" ]; then
    echo "=== распаковка ==="
    mkdir -p "$RAW/extracted"
    tar -xzf "$ARCHIVE" -C "$RAW/extracted"
fi
echo "распаковано, верхний уровень:"
ls "$RAW/extracted" | head -10
echo "изображений найдено: $(find "$RAW/extracted" -type f \( -name '*.png' -o -name '*.jpg' \) | wc -l)"
echo "JSON найдено:"
find "$RAW/extracted" -name '*.json' -printf '  %s %p\n' 2>/dev/null | sort -rn | head -5

# BePLi хранит ВСЕ 118 572 аннотации в RLE, а не полигонами — без декодера
# конвертер даёт ноль объектов. pycocotools нужен только здесь.
python -c "import pycocotools" 2>/dev/null || pip install --quiet pycocotools
python -c "from pycocotools import mask; print('pycocotools готов')"

echo
echo "=== конвертация в YOLO-seg (все 13 классов сводятся в один) ==="
ARGS=""
[ -n "$MAX_IMAGES" ] && ARGS="--max-images $MAX_IMAGES"
python -u "$HOME/dp/projekt/tools/convert_external_dataset.py" \
    --source coco --root "$RAW/extracted" --out "$OUT" \
    --val-ratio 0.1 --seed 0 --min-area 16 $ARGS

echo
echo "=== ИТОГ ==="
for sp in train val; do
    echo "  $sp: $(ls "$OUT/images/$sp" 2>/dev/null | wc -l) изображений"
done
du -sh "$OUT" 2>/dev/null
cat "$OUT/data.yaml" 2>/dev/null
