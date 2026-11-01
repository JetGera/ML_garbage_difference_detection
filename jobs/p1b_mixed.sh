#!/bin/bash
# P1b: обучение на СМЕСИ — тайлы (масштаб) + полные кадры (контекст) + негативы.
#
# Обоснование из P1 (7 сентября 2026):
#   только тайлы        IoU 0.2962  — теряется контекст сцены
#   полные кадры (база) IoU 0.3834
#   тайлы + негативы    IoU 0.4687  — негативы дали +0.173
# Гипотеза: смесь даёт масштаб от тайлов и контекст от полных кадров -> выше 0.469.
#
#   sbatch ~/dp/jobs/p1b_mixed.sh [эпох] [batch]

#SBATCH --job-name=p1b_mixed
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

EPOCHS="${1:-80}"
BATCH="${2:-16}"
DS="$PROJECT_DIR/datasets/tiles_mixed"
SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
RUNS="$PROJECT_DIR/results/runs"
RUN_NAME="p1b_mixed"

echo "=== 1/2 сборка смешанного датасета ==="
# Сплит по сцене — единый для тайлов и полных кадров, иначе утечка.
python "$HOME/dp/projekt/tools/build_custom_yolo_dataset.py" --tiles --mixed \
    --src-root "$SRC" \
    --out-root "$DS" \
    --train 0.8 --val 0.2 \
    --empty-ratio 0.15 \
    --after-negatives 300 \
    --full-frame-negatives 30

echo
echo "состав train: $(ls "$DS/images/train" | wc -l), val: $(ls "$DS/images/val" | wc -l)"
echo "  полных кадров в val: $(ls "$DS/images/val" | grep -c "__full" || echo 0)"
echo "  тайлов в val:        $(ls "$DS/images/val" | grep -vc "__full" || echo 0)"

echo
echo "=== 2/2 обучение ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
START=$(date +%s)
python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$DS/data.yaml" \
    --weights "$PROJECT_DIR/weights/yolo26m_seg_taco_best.pt" \
    --project "$RUNS" \
    --name "$RUN_NAME" \
    --epochs "$EPOCHS" \
    --batch "$BATCH" \
    --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" \
    --device 0
END=$(date +%s)

echo
echo "=== ГОТОВО за $(( (END-START)/60 )) мин ==="
BEST="$RUNS/$RUN_NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    cp "$BEST" "$PROJECT_DIR/weights/${RUN_NAME}_best.pt"
    ls -lh "$PROJECT_DIR/weights/${RUN_NAME}_best.pt"
    tail -2 "$RUNS/$RUN_NAME/results.csv"
else
    echo "ВНИМАНИЕ: best.pt не создан"
fi
