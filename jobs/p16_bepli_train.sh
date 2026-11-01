#!/bin/bash
# P16: обучение с BePLi — самый крупный доступный внешний набор.
#
# Соотношение данных: наши 596 тайлов, DWSD 700 изображений / 3813 объектов,
# BePLi 3722 изображения / ~123 000 объектов. BePLi в 32 раза больше DWSD
# по объектам, но домен дальше (пляж, грунт) и плотность иная — 33 объекта
# на кадр против единиц у нас.
#
# ⚠️ ЛИЦЕНЗИЯ BePLi — CC BY-NC-SA 4.0 (некоммерческая, с наследованием).
# Веса из этой ветки годятся для работы и исследования, но НЕ для коммерческого
# развёртывания. Поэтому ветка отдельная: если результат не окупит ограничение,
# в поставку идут веса без BePLi.
#
# Два варианта, чтобы отделить эффект объёма от эффекта домена:
#   full  — весь BePLi
#   quart — четверть BePLi (сопоставимо по объёму с несколькими DWSD)
#
#   sbatch --array=0-3%2 ~/dp/jobs/p16_bepli_train.sh full
#   sbatch --array=0-3%2 ~/dp/jobs/p16_bepli_train.sh quart

#SBATCH --job-name=p16_bepli
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

# Вариант задаётся аргументом, сид — индексом массива. Прежняя схема упаковывала
# оба в индекс (I/2 и I%2) и не давала запустить больше двух сидов на вариант,
# а два сида в этом проекте трижды дали ложный ответ.
#   sbatch --array=0-3%2 p16_bepli_train.sh full
V="${1:-full}"
case "$V" in full|quart) ;; *) echo "вариант должен быть full или quart"; exit 1 ;; esac
SEED="${SLURM_ARRAY_TASK_ID:-0}"
NAME="p16_${V}_s${SEED}"

OURS="$PROJECT_DIR/datasets/tiles_v2_neg"
DWSD="$PROJECT_DIR/datasets/external/dwsd_yolo"
BEPLI="$PROJECT_DIR/datasets/external/bepli_yolo"
MIX="$PROJECT_DIR/datasets/mix_v2_dwsd_bepli_$V"
RUNS="$PROJECT_DIR/results/runs"

[ -f "$BEPLI/data.yaml" ] || { echo "ОШИБКА: BePLi не сконвертирован"; exit 1; }

# Набор собирает только сид 0; остальные ждут готовый data.yaml.
if [ ! -f "$MIX/data.yaml" ] && [ "$SEED" = "0" ]; then   # набор собирает только сид 0
    echo "--- собираю набор: наши + DWSD + BePLi ($V) ---"
    for sp in train val; do mkdir -p "$MIX/images/$sp" "$MIX/labels/$sp"; done
    for SRC in "$OURS" "$DWSD"; do
        cp "$SRC"/images/train/* "$MIX/images/train/" 2>/dev/null || true
        cp "$SRC"/labels/train/* "$MIX/labels/train/" 2>/dev/null || true
    done
    # Проверочная часть — только наши тайлы: метрика должна мерить наш домен.
    cp "$OURS"/images/val/* "$MIX/images/val/" 2>/dev/null || true
    cp "$OURS"/labels/val/* "$MIX/labels/val/" 2>/dev/null || true

    # Прореживание детерминированное (каждый N-й по отсортированному списку),
    # чтобы вариант quart был воспроизводим и сравним между сидами.
    STEP=1; [ "$V" = "quart" ] && STEP=4
    n=0
    for f in $(ls "$BEPLI/images/train" | sort); do
        n=$((n+1))
        [ $(( (n-1) % STEP )) -eq 0 ] || continue
        cp "$BEPLI/images/train/$f" "$MIX/images/train/" 2>/dev/null || true
        cp "$BEPLI/labels/train/${f%.jpg}.txt" "$MIX/labels/train/" 2>/dev/null || true
    done

    python - "$MIX" <<'PY'
import sys, yaml
from pathlib import Path
root = Path(sys.argv[1])
(root / "data.yaml").write_text(yaml.safe_dump({
    "path": str(root), "train": "images/train", "val": "images/val",
    "names": {0: "trash"}}, sort_keys=False), encoding="utf-8")
print("data.yaml готов")
PY
    echo "train: $(ls "$MIX/images/train" | wc -l), val: $(ls "$MIX/images/val" | wc -l)"
fi

for i in $(seq 1 90); do [ -f "$MIX/data.yaml" ] && break; sleep 20; done
[ -f "$MIX/data.yaml" ] || { echo "ОШИБКА: набор не собрался"; exit 1; }

echo "=== $NAME | набор: $MIX/data.yaml ($(ls "$MIX/images/train" | wc -l) изображений) ==="
python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$MIX/data.yaml" \
    --weights "$PROJECT_DIR/weights/yolo26l-seg.pt" \
    --model "$PROJECT_DIR/weights/yolo26l-seg.pt" \
    --project "$RUNS" --name "$NAME" \
    --epochs 60 --batch 16 --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0 \
    --optimizer SGD --lr0 0.01 --seed "$SEED"

BEST="$RUNS/$NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
    awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "лучший mAP50(M)=%.4f на эпохе %s\n", m, e}' \
        "$RUNS/$NAME/results.csv"
fi
