#!/bin/bash
# P14: TensorRT-движок — что реально удалось собрать и сколько это даёт.
#
# История трёх попыток, ради которой этот файл и написан так:
#   1. dynamic=True, батч не задан  -> движок собрался, но профиль принимал ОДНУ
#      картинку. Все 38 сцен с тайлингом падали с IndexError, 17 мелких проходили;
#      в сводке это выглядело как «IoU 0.4997 (n=17)», то есть как потеря качества,
#      хотя две трети данных просто не обработались.
#   2. dynamic=True, batch=4, workspace 8 ГБ  -> сборка упала: TensorRT запросил 8.59 ГБ.
#   3. dynamic=True, batch=4, workspace 32 ГБ -> сборка упала иначе: при динамических
#      формах и батче 4 автотюнер перебирает тактики на 352 ГБ, чего нет и на H200.
#
# Отсюда рабочая конфигурация: ФИКСИРОВАННЫЕ формы, батч 1, а пайплайн шлёт тайлы
# по одному. Батчинг тайлов при этом теряется, поэтому сравнивать надо не с обычным
# прогоном .pt, а с .pt в той же конфигурации — иначе разница будет не про TensorRT.
#
#   sbatch ~/dp/jobs/p14_engine.sh
#   sbatch ~/dp/jobs/p14_engine.sh p4_mix_s0_best.pt

#SBATCH --job-name=p14_engine
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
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
cd "$HOME/dp/projekt"
export YOLO_AUTOINSTALL=false

W="${1:-p4_mix_s0_best.pt}"
WORKSPACE="${2:-16}"
BASE="${W%.pt}"
EXPORT_DIR="$PROJECT_DIR/weights/export"
D="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
ENGINE="$EXPORT_DIR/${BASE}.engine"

cp -f "$PROJECT_DIR/weights/$W" "$EXPORT_DIR/$W"
rm -f "$ENGINE"

echo "=== сборка движка: фиксированные формы, батч 1, рабочая область $WORKSPACE ГБ ==="
python -u tools/export_backends.py --weights "$EXPORT_DIR/$W" \
    --formats engine --imgsz 1280 --batch 1 --no-dynamic --workspace "$WORKSPACE"

if [ ! -e "$ENGINE" ]; then
    echo "ОШИБКА: движок не собрался — дальше мерить нечего"
    exit 1
fi

# Сравниваем две конфигурации, различающиеся ТОЛЬКО бэкендом.
for BACKEND in engine pt; do
    case "$BACKEND" in
        engine) M="$ENGINE" ;;
        pt)     M="$EXPORT_DIR/$W" ;;
    esac
    echo
    echo "=========================================================="
    echo "  $BACKEND, тайлы по одному   ($(du -h "$M" | cut -f1))"
    echo "=========================================================="
    YOLO26_SEG_WEIGHTS="$M" YOLO26_TILE_BATCH=1 python -u tools/benchmark_pipeline.py \
        --pairs-root "$D" --limit 8 --device cuda \
        --method yolo26_seg --no-artifacts 2>&1 \
        | grep -E "^детектор|ИТОГО медиана|минимум|максимум|ЦЕЛЬ:|VRAM пик|ПАМЯТЬ" | sed 's|^|    |'

    echo "  -- качество --"
    YOLO26_SEG_WEIGHTS="$M" YOLO26_TILE_BATCH=1 python -u tools/eval_cv.py \
        --methods yolo26_seg --folds 5 --device auto --dataset-root "$D" \
        --out-root "$PROJECT_DIR/results/eval_b1_$BACKEND" 2>&1 \
        | grep -E "yolo26_seg: IoU|ВНИМАНИЕ|без маски" | sed 's|^|    |'
done

echo
echo "Опорные числа .pt при штатном батче тайлов 4: IoU 0.6074, детектор 1242 мс."
echo "Если движок не быстрее .pt в той же конфигурации — TensorRT этому пайплайну не нужен."
