#!/bin/bash
# P1, шаг 1: нарезка тайлового датасета под масштаб инференса.
# CPU-задача — GPU здесь не нужен, а процессорных часов у нас 44 237.
#
#   sbatch ~/dp/jobs/p1_tiles.sh
#
# Делает два набора:
#   tiles_v1      — 273 тайла (все с мусором + 15% пустых)      -> базовый прогон
#   tiles_v1_neg  — 573 тайла (то же + 300 негативов из "после") -> проверка гипотезы о ложных площадях

#SBATCH --job-name=p1_tiles
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --account=perun26011508
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base

SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
BUILDER="$HOME/dp/projekt/tools/build_custom_yolo_dataset.py"

echo "Node: $(hostname) | CPUs: $SLURM_CPUS_PER_TASK"
echo "Источник: $SRC"
ls "$SRC" | wc -l | xargs echo "папок в источнике:"
echo

echo "############ 1/2 базовый набор (без негативов) ############"
python "$BUILDER" --tiles \
    --src-root "$SRC" \
    --out-root "$PROJECT_DIR/datasets/tiles_v1" \
    --train 0.8 --val 0.2 \
    --empty-ratio 0.15 \
    --after-negatives 0

echo
echo "############ 2/2 набор с негативами из 'после' ############"
python "$BUILDER" --tiles \
    --src-root "$SRC" \
    --out-root "$PROJECT_DIR/datasets/tiles_v1_neg" \
    --train 0.8 --val 0.2 \
    --empty-ratio 0.15 \
    --after-negatives 300

echo
echo "=== ИТОГ ==="
for d in tiles_v1 tiles_v1_neg; do
    p="$PROJECT_DIR/datasets/$d"
    echo "$d:"
    for s in train val; do
        n=$(ls "$p/images/$s" 2>/dev/null | wc -l)
        echo "   $s: $n изображений"
    done
    du -sh "$p" | awk '{print "   размер: "$1}'
    echo "   data.yaml:"; sed 's/^/     /' "$p/data.yaml"
done
