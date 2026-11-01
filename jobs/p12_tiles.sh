#!/bin/bash
# P12, шаг 1: пересборка тайлов исправленным нарезчиком.
#
# Прежний нарезчик разбирал только скобочную форму имён ('before (1).jpg'), которой
# в наборе нет — реальные имена это 'before 1.JPG'. Из-за этого в папках 43, 44, 45
# вторая размеченная пара терялась, и обучение шло по 52 сценам из 55. Оценка страдала
# тем же (исправлено 17.09.2026), поэтому наборы приводятся в соответствие.
#
#   sbatch ~/dp/jobs/p12_tiles.sh

#SBATCH --job-name=p12_tiles
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --account=perun26011508
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:40:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
BUILDER="$HOME/dp/projekt/tools/build_custom_yolo_dataset.py"
OUT="$PROJECT_DIR/datasets/tiles_v2_neg"

echo "Node: $(hostname) | источник: $SRC"
python - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "/mnt/home/mastke283/dp/projekt")
sys.path.insert(0, "/mnt/home/mastke283/dp/projekt/metrics")
from extract_method_metrics import discover_pairs
pairs, skipped = discover_pairs(Path("/mnt/project/perun26011508/datasets/Dataset/!masks_for_training"))
print("пар в источнике: %d (пропущено каталогов: %d)" % (len(pairs), len(skipped)))
assert len(pairs) == 55, "нарезать имеет смысл только на исправленном коде (ожидалось 55 пар)"
PY

# Настройки те же, что у tiles_v1_neg: сравнение имеет смысл только при одном отличии —
# составе сцен. Менять заодно перекрытие или долю негативов нельзя, иначе эффект
# трёх добавленных сцен будет не отделить от эффекта смены настроек.
python "$BUILDER" --tiles \
    --src-root "$SRC" --out-root "$OUT" \
    --train 0.8 --val 0.2 --empty-ratio 0.15 --after-negatives 300

echo
echo "=== СРАВНЕНИЕ С ПРЕЖНИМ НАБОРОМ ==="
for d in tiles_v1_neg tiles_v2_neg; do
    p="$PROJECT_DIR/datasets/$d"
    tr=$(ls "$p/images/train" 2>/dev/null | wc -l)
    va=$(ls "$p/images/val" 2>/dev/null | wc -l)
    lb=$(cat "$p"/labels/train/*.txt 2>/dev/null | wc -l)
    echo "$d: train $tr, val $va, объектов в train $lb"
done
