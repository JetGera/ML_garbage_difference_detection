#!/bin/bash
# P1, шаг 3: оценка обученных весов на всех парах через 5-fold CV.
# Цель — побить IoU 0.334 (текущий yolo26_seg после фильтра плоских блобов).
#
#   sbatch ~/dp/jobs/p1_eval.sh p1_tiles_base_best.pt p1_base          # полный прогон
#   sbatch ~/dp/jobs/p1_eval.sh p1_tiles_base_best.pt smoke        3    # проверка на 3 парах
#
# Веса подставляются в конфиг метода через переменную окружения, чтобы не править
# config.py на кластере: runner читает weights_path из конфига, а мы его перекрываем.

#SBATCH --job-name=p1_eval
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
# eval_cv тратит ~43 с на пару у yolo26_seg; 51 пара x 5 фолдов -> закладываем 3 ч

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base

WEIGHTS_NAME="${1:-p1_tiles_base_best.pt}"
TAG="${2:-p1_base}"
MAX_PAIRS="${3:-}"   # пусто = все пары; число = быстрая проверка
WEIGHTS_PATH="$PROJECT_DIR/weights/$WEIGHTS_NAME"
DATASET_ROOT="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
OUT="$PROJECT_DIR/results/eval_$TAG"

echo "==========================================================="
echo " Job:      $SLURM_JOB_ID на $(hostname)"
echo " Веса:     $WEIGHTS_PATH"
echo " Данные:   $DATASET_ROOT"
echo " Результат: $OUT"
echo "==========================================================="
[ -f "$WEIGHTS_PATH" ] || { echo "ОШИБКА: нет весов $WEIGHTS_PATH"; exit 1; }

# Пайплайн берёт веса из yolo26_seg/config.py. Перекрываем на лету копией конфига.
export YOLO26_SEG_WEIGHTS="$WEIGHTS_PATH"
mkdir -p "$OUT"

START=$(date +%s)
python "$HOME/dp/projekt/tools/eval_cv.py" \
    --methods yolo26_seg \
    --folds 5 \
    --device cuda \
    --dataset-root "$DATASET_ROOT" \
    --out-root "$OUT"
END=$(date +%s)

echo
echo "=== ГОТОВО за $(( (END-START)/60 )) мин ==="
find "$OUT" -name "*.json" -newermt "-1 hour" | head -5
echo
echo "--- сводка (IoU нужно сравнить с базовым 0.334) ---"
OUT="$OUT" python - <<'PY'
import json, os, glob
out = os.environ.get("OUT", "")
files = sorted(glob.glob(os.path.join(out, "**", "*.json"), recursive=True))
for f in files[-3:]:
    try:
        d = json.load(open(f, encoding="utf-8"))
    except Exception as e:
        print("не прочитан", f, e); continue
    print("\n==", os.path.basename(f))
    def walk(o, depth=0):
        if depth > 3: return
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, (int, float)) and any(s in k.lower() for s in ("iou", "recall", "precision", "f1", "acc")):
                    print("   %-28s %s" % (k, round(v, 4) if isinstance(v, float) else v))
                elif isinstance(v, (dict, list)):
                    walk(v, depth + 1)
        elif isinstance(o, list):
            for v in o[:5]:
                walk(v, depth + 1)
    walk(d)
PY
