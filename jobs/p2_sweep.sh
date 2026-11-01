#!/bin/bash
# P2: настоящий перебор гиперпараметров как SLURM job array.
#
# Почему массивом, а не пачкой sbatch: на PERUN лимит 4 узла одновременно,
# пятая задача отклоняется. `--array=...%4` держит ровно 4 в работе.
#
# Почему optimizer задан ЯВНО: при `optimizer=auto` Ultralytics молча игнорирует lr0
# ("'optimizer=auto' found, ignoring 'lr0=0.005'"), и перебор скорости обучения
# превращается в 16 одинаковых прогонов.
#
# Почему по 2 сида на точку: проверочный набор 49 элементов, mAP50(M) скачет
# 0.30-0.47 между эпохами, и best.pt выбирается по этой шумной метрике.
# Без усреднения часть разницы между конфигурациями — шум выбора чекпоинта.
#
#   sbatch ~/dp/jobs/p2_sweep.sh
#   sbatch ~/dp/jobs/p2_sweep.sh tiles_v1_neg 60      # другой датасет / меньше эпох

#SBATCH --job-name=p2_sweep
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --array=0-15%4

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

DATASET="${1:-tiles_v1_neg}"
EPOCHS="${2:-80}"
I=$SLURM_ARRAY_TASK_ID

# Сетка: 8 конфигураций x 2 сида. Перебираем то, что реально влияет и до сих пор
# ни разу не проверялось: оптимизатор, скорость обучения, силу аугментаций.
CONFIGS=(
  "AdamW 0.002 0.3 0.6"   # 0: как сейчас, но с явным оптимизатором — опорная точка
  "AdamW 0.001 0.3 0.6"   # 1: медленнее
  "AdamW 0.004 0.3 0.6"   # 2: быстрее
  "AdamW 0.002 0.0 0.6"   # 3: без copy-paste
  "AdamW 0.002 0.5 0.6"   # 4: сильнее copy-paste (мелкие объекты)
  "AdamW 0.002 0.3 0.3"   # 5: слабее масштабная аугментация
  "SGD   0.01  0.3 0.6"   # 6: SGD, обычный для детекторов lr
  "SGD   0.02  0.3 0.6"   # 7: SGD быстрее
)
CFG_I=$(( I / 2 ))
SEED=$(( I % 2 ))
read -r OPT LR CP SC <<< "${CONFIGS[$CFG_I]}"

NAME="p2_c${CFG_I}_s${SEED}"
DATA="$PROJECT_DIR/datasets/$DATASET/data.yaml"

echo "==========================================================="
echo " array task $I -> конфигурация $CFG_I, сид $SEED"
echo " optimizer=$OPT lr0=$LR copy_paste=$CP scale=$SC epochs=$EPOCHS"
echo " прогон: $NAME"
echo "==========================================================="

python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$DATA" \
    --weights "$PROJECT_DIR/weights/yolo26m_seg_taco_best.pt" \
    --project "$PROJECT_DIR/results/runs" --name "$NAME" \
    --epochs "$EPOCHS" --batch 16 --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0 \
    --optimizer "$OPT" --lr0 "$LR" --seed "$SEED" \
    --copy-paste "$CP" --scale "$SC"

BEST="$PROJECT_DIR/results/runs/$NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
    echo "готово: weights/${NAME}_best.pt"
    # Лучший mAP50(M) — грубый ориентир; настоящий отбор идёт по eval_cv и гибриду.
    awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "лучший mAP50(M)=%.4f на эпохе %s\n", m, e}' \
        "$PROJECT_DIR/results/runs/$NAME/results.csv"
fi
