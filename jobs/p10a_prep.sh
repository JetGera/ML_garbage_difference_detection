#!/bin/bash
# P10a: подготовка данных для эксперимента с синтетикой — банк, сцены, тайловые наборы.
#
# Почему отдельной задачей, а не внутри обучения. В массиве `--array=0-15%4` четыре
# одновременные задачи — это один и тот же вариант с разными сидами, и все четыре
# полезли бы строить один каталог датасета. Ровно этот класс дефекта (два процесса,
# один файл) 21 сентября испортил кэши сигналов у hybrid_check. Подготовка поэтому
# идёт одна, до обучения, и обучение только читает готовое.
#
# CPU-задача: нарезка и синтез не требуют GPU.
#
#   sbatch ~/dp/jobs/p10a_prep.sh

#SBATCH --job-name=p10a_prep
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --account=perun26011508
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
BANK="$PROJECT_DIR/datasets/synthetic/bank"
TOOLS="$HOME/dp/projekt/tools"
COUNTS=(0 100 200 400)

echo "=== 1/3 банк инстансов ==="
if [ -f "$BANK/instances.json" ]; then
    echo "уже есть: $(python -c "import json;print(len(json.load(open('$BANK/instances.json'))))" ) инстансов"
else
    python -u "$TOOLS/build_synthetic_scenes.py" extract --src-root "$SRC" --out "$BANK"
fi

echo
echo "=== 2/3 синтетические сцены ==="
for COUNT in "${COUNTS[@]}"; do
    [ "$COUNT" -eq 0 ] && continue
    SCENES="$PROJECT_DIR/datasets/synthetic/scenes_${COUNT}"
    if [ -d "$SCENES" ]; then
        echo "$COUNT: уже есть ($(ls "$SCENES" | grep -c '^synth__' || echo 0) сцен)"
        continue
    fi
    echo "--- генерация $COUNT сцен ---"
    python -u "$TOOLS/build_synthetic_scenes.py" compose \
        --bank "$BANK" --out "$SCENES" --src-root "$SRC" --count "$COUNT" --seed 0
    python -u "$TOOLS/build_synthetic_scenes.py" sheet \
        --scenes "$SCENES" --out "$SCENES/_contact_sheet.jpg" --limit 36 --raw
done

echo
echo "=== 3/3 тайловые наборы ==="
for COUNT in "${COUNTS[@]}"; do
    DS="$PROJECT_DIR/datasets/tiles_synth${COUNT}"
    if [ -f "$DS/data.yaml" ]; then
        echo "$COUNT: уже есть"
        continue
    fi
    EXTRA=()
    [ "$COUNT" -gt 0 ] && EXTRA=(--extra-src-root "$PROJECT_DIR/datasets/synthetic/scenes_${COUNT}")
    echo "--- сборка tiles_synth${COUNT} ---"
    python -u "$TOOLS/build_custom_yolo_dataset.py" --tiles \
        --src-root "$SRC" --out-root "$DS" \
        --train 0.8 --val 0.2 --empty-ratio 0.15 --after-negatives 300 \
        "${EXTRA[@]}"
done

echo
echo "=== сводка ==="
printf '%-10s %8s %8s %10s %9s\n' 'вариант' 'train' 'val' 'синт.train' 'синт.val'
FAIL=0
for COUNT in "${COUNTS[@]}"; do
    DS="$PROJECT_DIR/datasets/tiles_synth${COUNT}"
    TR=$(ls "$DS/images/train" 2>/dev/null | wc -l)
    VA=$(ls "$DS/images/val" 2>/dev/null | wc -l)
    ST=$(ls "$DS/images/train" 2>/dev/null | grep -c '^synth__' || true)
    SV=$(ls "$DS/images/val" 2>/dev/null | grep -c '^synth__' || true)
    printf '%-10s %8s %8s %10s %9s\n' "$COUNT" "$TR" "$VA" "$ST" "$SV"
    # Валидация обязана остаться чисто реальной, иначе метрика меряет сама себя.
    [ "$SV" -ne 0 ] && { echo "ОШИБКА: утечка синтетики в val у варианта $COUNT"; FAIL=1; }
done
[ "$FAIL" -eq 0 ] || exit 1
echo
echo "подготовка завершена, можно подавать p10_synthetic.sh"
