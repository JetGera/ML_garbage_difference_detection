#!/bin/bash
# P1c: тот же тайловый набор, но втрое больше негативов из фото "после".
#
# Обоснование (7 сентября 2026): негативы — единственный фактор с доказанным вкладом.
#   только тайлы            IoU 0.2962
#   + 300 негативов         IoU 0.4687   (+0.173)
#   + полные кадры (смесь)  IoU 0.4294   (-0.039 — контекст не помог)
# Прошлый прогон брал первые 300 попавшихся тайлов; потолок ~645 (43 train-сцены x 15).
# Проверяем, исчерпан ли фактор.
#
#   sbatch ~/dp/jobs/p1c_moreneg.sh [негативов] [эпох] [batch]

#SBATCH --job-name=p1c_moreneg
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base

NEG="${1:-600}"
EPOCHS="${2:-80}"
BATCH="${3:-16}"
DS="$PROJECT_DIR/datasets/tiles_neg${NEG}"
SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
RUNS="$PROJECT_DIR/results/runs"
RUN_NAME="p1c_neg${NEG}"

echo "=== 1/2 сборка: тайлы + $NEG негативов (без полных кадров) ==="
python "$HOME/dp/projekt/tools/build_custom_yolo_dataset.py" --tiles \
    --src-root "$SRC" \
    --out-root "$DS" \
    --train 0.8 --val 0.2 \
    --empty-ratio 0.15 \
    --after-negatives "$NEG"

TR=$(ls "$DS/images/train" | wc -l)
NEGF=$(ls "$DS/images/train" | grep -c "__neg" || echo 0)
echo
echo "train: $TR (из них негативов $NEGF, доля $(awk "BEGIN{printf \"%.0f%%\", 100*$NEGF/$TR}"))"
echo "val:   $(ls "$DS/images/val" | wc -l)"

echo
echo "=== 2/2 обучение ==="
START=$(date +%s)
python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$DS/data.yaml" \
    --weights "$PROJECT_DIR/weights/yolo26m_seg_taco_best.pt" \
    --project "$RUNS" --name "$RUN_NAME" \
    --epochs "$EPOCHS" --batch "$BATCH" --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0
END=$(date +%s)

echo
echo "=== ГОТОВО за $(( (END-START)/60 )) мин ==="
BEST="$RUNS/$RUN_NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    cp "$BEST" "$PROJECT_DIR/weights/${RUN_NAME}_best.pt"
    ls -lh "$PROJECT_DIR/weights/${RUN_NAME}_best.pt"
fi
