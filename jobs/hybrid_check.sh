#!/bin/bash
# Проверка ГИБРИДА с новыми весами детектора.
#
# Зачем отдельно от eval_cv: гибрид опирается не на IoU маски, а на УБЫЛЬ ПЛОЩАДИ
# между "до" и "после" (вес 0.3), сигнал загрязнённости от EfficientNet (0.5)
# и CLIP-разницу (0.2). Улучшение IoU детектора не гарантирует улучшения убыли
# площади: если модель находит больше и на "до", и на "после", дельта не меняется.
# Плюс веса фьюжна подобраны grid-search под ПРЕЖНЮЮ модель.
#
#   sbatch ~/dp/jobs/hybrid_check.sh <веса.pt> <тег>
# Например: sbatch ~/dp/jobs/hybrid_check.sh p1b_mixed_best.pt mixed

#SBATCH --job-name=hybrid_check
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base

WEIGHTS_NAME="${1:-p1_tiles_neg_best.pt}"
TAG="${2:-tilesneg}"
# Аргументы начиная с третьего — присваивания вида ИМЯ=значение, они экспортируются
# в окружение. Так проверяется вариант постобработки без отдельного скрипта:
#   sbatch hybrid_check.sh p4_mix_s0_best.pt nolarge YOLO26_HUGE_FILTER=0 YOLO26_LARGE_BLOB_FILTERS=0
# Передать это через sbatch --export нельзя: на PERUN он отвечает
# "user env retrieval failed requeued held".
for kv in "${@:3}"; do
    case "$kv" in
        *=*) export "$kv"; echo "переопределение: $kv" ;;
        *) echo "пропускаю аргумент без '=': $kv" ;;
    esac
done
export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/$WEIGHTS_NAME"
export EFFICIENTNET_CLS_WEIGHTS="$PROJECT_DIR/weights/efficientnet_best.pt"

echo "==========================================================="
echo " Job:   ${SLURM_JOB_ID:-вне SLURM} на $(hostname)"
echo " YOLO:  $YOLO26_SEG_WEIGHTS"
echo " EffNet: $EFFICIENTNET_CLS_WEIGHTS"
echo " Тег:   $TAG"
echo "==========================================================="
[ -f "$YOLO26_SEG_WEIGHTS" ] || { echo "ОШИБКА: нет $YOLO26_SEG_WEIGHTS"; exit 1; }
[ -f "$EFFICIENTNET_CLS_WEIGHTS" ] || { echo "ОШИБКА: нет весов EfficientNet"; exit 1; }

cd "$HOME/dp/projekt"

# Кэш сигналов уникален на тег ПО ПУТИ, а не переносом файла.
#
# Прежняя схема (mv старого кэша в начале, cp итогового в конце) держалась только
# на том, что задачи идут по одной. 21 сентября 2026 две задачи (87240 и 87241)
# оказались на gpu01 одновременно, обе писали в общий signals.json после каждой
# пары и затирали друг друга; вторая вдобавок унесла рабочий файл первой командой
# mv. Итог: в копии одной из них 182 записи вместо 187, а числа обеих перемешаны.
# Теперь путь задаётся переменной, и параллельные прогоны физически не пересекаются.
CACHE_DIR="$PROJECT_DIR/results/signals_cache"
mkdir -p "$CACHE_DIR"
export HYBRID_SIGNALS_CACHE="$CACHE_DIR/signals_$TAG.json"
echo "кэш сигналов: $HYBRID_SIGNALS_CACHE"

echo
echo "=== 1/3 извлечение сигналов (самая долгая часть) ==="
START=$(date +%s)
python -u tools/eval_hybrid.py extract
echo "извлечение заняло $(( ($(date +%s)-START)/60 )) мин"

echo
echo "=== 2/3 текущие веса фьюжна: сбалансированная точность ==="
python -u tools/ablation.py 2>&1 | tail -30

echo
echo "=== 3/3 перебор весов фьюжна под новую модель ==="
python -u tools/eval_hybrid.py search 2>&1 | tail -25

echo
echo "=== кэш сигналов ==="
cp "$HYBRID_SIGNALS_CACHE" "$PROJECT_DIR/results/signals_$TAG.json" 2>/dev/null
ls -lh "$PROJECT_DIR/results/signals_$TAG.json"
# Контроль полноты: неполный кэш означает, что прогон с чем-то пересёкся.
python - <<'PY'
import json, os
from pathlib import Path
path = Path(os.environ["HYBRID_SIGNALS_CACHE"])
records = json.loads(path.read_text(encoding="utf-8"))
ok = [r for r in records if r.get("signals") and not r.get("error")]
pos = sum(1 for r in ok if r["label"] == 1)
print(f"записей в кэше: {len(ok)} (+{pos} / -{len(ok) - pos})")
PY
