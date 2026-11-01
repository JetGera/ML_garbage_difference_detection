#!/bin/bash
# P10: синтетические сцены из банка инстансов — данные без новых фотографий.
#
# Обоснование. Единственные два фактора с доказанным вкладом — это ДАННЫЕ:
#   негативы из "после"     IoU 0.2962 -> 0.4687  (+0.173)
#   внешний DWSD            среднее то же, но разброс между сидами упал в 10 раз
# Новых фото и масок не будет, поэтому третий источник данных — синтез из уже имеющихся:
# 445 инстансов мусора, вырезанных по ручным маскам, вклеиваются в проверенно чистые
# снимки "после". Маска известна по построению, выравнивание не нужно (в отличие от
# обратного направления, где паралакс после гомографии доходит до 440 px).
#
# Сетка: 4 варианта x 4 сида = 16 прогонов, лимит 4 узла.
#   0 синтетических сцен (контроль) / 100 / 200 / 400
#
#   sbatch --array=0-15%4 ~/dp/jobs/p10_synthetic.sh [эпох] [batch]

#SBATCH --job-name=p10_synth
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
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

# Позиционные аргументы, а не --export: SLURM на PERUN отвечает на
# --export=ALL,VAR=... состоянием "user env retrieval failed requeued held".
COUNTS=(0 100 200 400)
# Вариант меняется быстрее сида: при `%4` одновременно идут четыре РАЗНЫХ варианта,
# а не четыре сида одного. Так одновременные задачи не делят ни один каталог.
CFG_I=$(( SLURM_ARRAY_TASK_ID % 4 ))
SEED=$(( SLURM_ARRAY_TASK_ID / 4 ))
COUNT="${COUNTS[$CFG_I]}"

SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
BANK="$PROJECT_DIR/datasets/synthetic/bank"
SCENES="$PROJECT_DIR/datasets/synthetic/scenes_${COUNT}"
DS="$PROJECT_DIR/datasets/tiles_synth${COUNT}"
RUNS="$PROJECT_DIR/results/runs"
RUN_NAME="p10_synth${COUNT}_s${SEED}"
TOOLS="$HOME/dp/projekt/tools"

echo "=== вариант: $COUNT синтетических сцен, сид $SEED ==="

# Подготовка данных вынесена в p10a_prep.sh и должна быть выполнена ДО этого массива.
# Внутри массива её делать нельзя: при `%4` четыре одновременные задачи — это один и тот
# же вариант с разными сидами, и все четыре полезли бы строить один каталог.
if [ ! -f "$DS/data.yaml" ]; then
    echo "ОШИБКА: нет $DS/data.yaml — сначала прогоните p10a_prep.sh"
    exit 1
fi

TR=$(ls "$DS/images/train" | wc -l)
SY=$(ls "$DS/images/train" | grep -c "^synth__" || true)
SY_VAL=$(ls "$DS/images/val" | grep -c "^synth__" || true)
echo "train: $TR (синтетических $SY), val: $(ls "$DS/images/val" | wc -l)"
if [ "$SY_VAL" -ne 0 ]; then
    echo "ОШИБКА: $SY_VAL синтетических тайлов в val — утечка сплита"
    exit 1
fi

echo
echo "=== обучение ==="
START=$(date +%s)
python "$TOOLS/run_yolo_custom_train_v2.py" \
    --data "$DS/data.yaml" \
    --weights "$PROJECT_DIR/weights/yolo26m_seg_taco_best.pt" \
    --project "$RUNS" --name "$RUN_NAME" \
    --epochs "$EPOCHS" --batch "$BATCH" --imgsz 1280 \
    --optimizer SGD --lr0 0.01 --seed "$SEED" \
    --workers "$SLURM_CPUS_PER_TASK" --device 0
END=$(date +%s)

echo
echo "=== ГОТОВО за $(( (END-START)/60 )) мин ==="
BEST="$RUNS/$RUN_NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    cp "$BEST" "$PROJECT_DIR/weights/${RUN_NAME}_best.pt"
    ls -lh "$PROJECT_DIR/weights/${RUN_NAME}_best.pt"
fi
