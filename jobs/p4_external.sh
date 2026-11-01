#!/bin/bash
# P4: дообучение с внешним набором DWSD (улицы/парки, 700 фото, 3813 объектов).
#
# Почему это перспективнее смены архитектуры: сравнение размеров m/l/x показало,
# что разброс между запусками (0.074) сопоставим с разницей между размерами (0.019-0.073).
# Упираемся не в ёмкость сети, а в количество размеченных сцен — у нас 568 объектов
# на 224 тайлах. DWSD добавляет 3813 объектов того же домена, в 6.7 раза больше.
#
# ⚠️ Риск, который надо измерить, а не предполагать: изображения DWSD приведены к 448x448,
# а мы работаем с тайлами 1280 в нативном разрешении. Это ровно то рассогласование
# масштабов, из-за которого затевался тайлинг. Поэтому вариант «только DWSD» тоже считаем —
# если он окажется плохим, значит домен не переносится и подмешивать нельзя.
#
#   sbatch --array=0-5%2 ~/dp/jobs/p4_external.sh

#SBATCH --job-name=p4_ext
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

I=$SLURM_ARRAY_TASK_ID
OURS="$PROJECT_DIR/datasets/tiles_v1_neg"
EXT="$PROJECT_DIR/datasets/external/dwsd_yolo"
MIX="$PROJECT_DIR/datasets/mix_ours_dwsd"
RUNS="$PROJECT_DIR/results/runs"

# 3 варианта x 2 сида. Размер l — победитель сравнения размеров.
VARIANTS=(ours_only mix ext_only)
V_I=$(( I / 2 ))
SEED=$(( I % 2 ))
V="${VARIANTS[$V_I]}"
NAME="p4_${V}_s${SEED}"

# Смешанный набор собираем один раз: копии наших тайлов + внешние изображения.
# Проверочная часть берётся ТОЛЬКО из наших данных — иначе метрика будет мерить
# качество на чужом домене, а нас интересует свой.
if [ "$V" = "mix" ] && [ ! -f "$MIX/data.yaml" ]; then
    echo "--- собираю смешанный набор ---"
    for sp in train val; do
        mkdir -p "$MIX/images/$sp" "$MIX/labels/$sp"
    done
    cp "$OURS"/images/train/* "$MIX/images/train/" 2>/dev/null || true
    cp "$OURS"/labels/train/* "$MIX/labels/train/" 2>/dev/null || true
    cp "$EXT"/images/train/* "$MIX/images/train/" 2>/dev/null || true
    cp "$EXT"/labels/train/* "$MIX/labels/train/" 2>/dev/null || true
    # val — только наш домен
    cp "$OURS"/images/val/* "$MIX/images/val/" 2>/dev/null || true
    cp "$OURS"/labels/val/* "$MIX/labels/val/" 2>/dev/null || true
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

case "$V" in
    ours_only) DATA="$OURS/data.yaml" ;;
    mix)       DATA="$MIX/data.yaml" ;;
    ext_only)  DATA="$EXT/data.yaml" ;;
esac

echo "=== $NAME | набор: $DATA ==="
[ -f "$DATA" ] || { echo "ОШИБКА: нет $DATA"; exit 1; }
grep -c "" "$DATA" >/dev/null

python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$DATA" \
    --weights "$PROJECT_DIR/weights/yolo26l-seg.pt" \
    --model "$PROJECT_DIR/weights/yolo26l-seg.pt" \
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
