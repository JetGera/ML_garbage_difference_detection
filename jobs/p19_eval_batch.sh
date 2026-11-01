#!/bin/bash
# P19: оценка партии весов на полных сценах одним массивом.
#
# Список кандидатов задаётся ШАБЛОНОМ имени, а не вшит в скрипт: партии приходят
# разные (p16_*, p10_synth*), и править файл под каждую — верный способ однажды
# перепутать тег. Сортировка детерминированная, поэтому индекс массива всегда
# указывает на один и тот же файл.
#
# Тег результата = имя весов без _best.pt плюс _v55, как у остальных пересчётов.
#
#   sbatch --array=0-15%4 ~/dp/jobs/p19_eval_batch.sh 'p10_synth*_best.pt'
#   sbatch --array=0-7%4  ~/dp/jobs/p19_eval_batch.sh 'p16_*_best.pt'
#
# Сколько задач нужно, покажет:
#   ls /mnt/project/perun26011508/weights/<шаблон> | wc -l
#
# ⚠️ Шаблон раскрывается в момент запуска КАЖДОЙ задачи, а не при подаче массива.
# Если во время работы массива в каталог добавятся веса, подходящие под шаблон,
# список вырастет и индексы сдвинутся — задача с номером N возьмёт уже другой файл.
# Поэтому: подавать массив только когда партия весов ДОСОБРАНА, либо шаблоном,
# который новые файлы не захватит. Каждая задача печатает "[N/ВСЕГО]" — если
# «ВСЕГО» в логах разных задач одного массива различается, список поехал.

#SBATCH --job-name=p19_eval
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"
cd "$HOME/dp/projekt"

I="${SLURM_ARRAY_TASK_ID:-0}"
PATTERN="${1:-p16_*_best.pt}"
# Суффикс тега: _v55 для пересчётов 17.09, _fz для итоговой замороженной настройки.
# Разные суффиксы нужны, чтобы новый прогон не перезаписал "latest" старого и числа
# двух настроек фильтров не смешались в одной таблице.
SUFFIX="${2:-_v55}"
D="$PROJECT_DIR/datasets/Dataset/!masks_for_training"

# shellcheck disable=SC2206
mapfile -t CANDIDATES < <(cd "$PROJECT_DIR/weights" && ls -1 $PATTERN 2>/dev/null | LC_ALL=C sort)
if [ "${#CANDIDATES[@]}" -eq 0 ]; then
    echo "ОШИБКА: по шаблону '$PATTERN' в $PROJECT_DIR/weights ничего не найдено"
    exit 1
fi
if [ "$I" -ge "${#CANDIDATES[@]}" ]; then
    echo "индекс $I вне списка (${#CANDIDATES[@]} кандидатов) — пропуск"
    exit 0
fi

W="${CANDIDATES[$I]}"
TAG="$(basename "$W" _best.pt)$SUFFIX"
export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/$W"

echo "=== [$((I+1))/${#CANDIDATES[@]}] $TAG ==="
echo "    веса: $YOLO26_SEG_WEIGHTS"
python -u tools/eval_cv.py --methods yolo26_seg --folds 5 --device auto \
    --dataset-root "$D" --out-root "$PROJECT_DIR/results/eval_$TAG"
