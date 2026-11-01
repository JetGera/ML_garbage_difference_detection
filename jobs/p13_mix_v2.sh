#!/bin/bash
# P13: соединение двух подтверждённых улучшений — исправленный набор сцен + внешний DWSD.
#
# Что известно по отдельности:
#   P4  — подмешивание DWSD не поднимает среднее, но снижает разброс между сидами
#         в 10 раз (0.074 -> 0.007). Модель `l` на одних наших данных нестабильна.
#   P12 — пересборка тайлов из 55 сцен вместо 52 дала лучший одиночный результат
#         (IoU 0.6393), но второй сид снова развалился (mAP 0.2984 на 5-й эпохе).
#
# Гипотеза: нестабильность P12 лечится тем же, чем лечилась в P4. Проверяется
# двумя сидами; если разброс снова упадёт до сотых, это и есть итоговая модель.
#
#   sbatch --array=0-1%2 ~/dp/jobs/p13_mix_v2.sh

#SBATCH --job-name=p13_mixv2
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

SEED="${SLURM_ARRAY_TASK_ID:-0}"
OURS="$PROJECT_DIR/datasets/tiles_v2_neg"
EXT="$PROJECT_DIR/datasets/external/dwsd_yolo"
MIX="$PROJECT_DIR/datasets/mix_v2_dwsd"
RUNS="$PROJECT_DIR/results/runs"
NAME="p13_mixv2_s${SEED}"

# Смешанный набор собирается один раз. Проверочная часть — ТОЛЬКО наши данные:
# иначе метрика будет мерить качество на чужом домене, а нас интересует свой.
# Сборку делает только первая задача массива, остальные ждут файл.
if [ ! -f "$MIX/data.yaml" ] && [ "$SEED" = "0" ]; then
    echo "--- собираю смешанный набор ---"
    for sp in train val; do mkdir -p "$MIX/images/$sp" "$MIX/labels/$sp"; done
    cp "$OURS"/images/train/* "$MIX/images/train/" 2>/dev/null || true
    cp "$OURS"/labels/train/* "$MIX/labels/train/" 2>/dev/null || true
    cp "$EXT"/images/train/*  "$MIX/images/train/" 2>/dev/null || true
    cp "$EXT"/labels/train/*  "$MIX/labels/train/" 2>/dev/null || true
    cp "$OURS"/images/val/*   "$MIX/images/val/"   2>/dev/null || true
    cp "$OURS"/labels/val/*   "$MIX/labels/val/"   2>/dev/null || true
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

for i in $(seq 1 60); do [ -f "$MIX/data.yaml" ] && break; sleep 10; done
[ -f "$MIX/data.yaml" ] || { echo "ОШИБКА: смешанный набор не собрался"; exit 1; }

echo "=== $NAME | набор: $MIX/data.yaml ==="
python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$MIX/data.yaml" \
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
