#!/bin/bash
# P11: пересчёт ключевых кандидатов на ИСПРАВЛЕННОМ коде.
#
# Почему пересчёт нужен. 17.09.2026 выяснилось, что на кластере отставали три файла:
#   metrics/extract_method_metrics.py  — поиск пар видел 52 сцены вместо 55
#                                        (в папках 43, 44, 45 по две размеченные пары)
#   yolo26_seg/postprocess.py          — бюджет стека масок 400 МБ вместо 2 ГБ,
#                                        из-за чего на плотных сценах маски считались
#                                        в пониженном разрешении
#   tools/build_custom_yolo_dataset.py — та же потеря трёх пар при нарезке тайлов
#
# Относительные выводы прежних прогонов это не ломает: дефект был общим для всех,
# и кто кого обгоняет, не менялось. Но абсолютные числа в работе должны быть
# посчитаны на полных данных и в полном разрешении, поэтому ключевые кандидаты
# пересчитываются здесь. Теги с суффиксом v55, чтобы прежние результаты остались.
#
#   sbatch --array=0-4%2 ~/dp/jobs/p11_final_eval.sh

#SBATCH --job-name=p11_eval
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
D="$PROJECT_DIR/datasets/Dataset/!masks_for_training"

# Кандидаты: три с фронта Парето плюс два опорных, относительно которых
# в работе считается прирост (первый тайловый и исходная модель).
CANDIDATES=(
  p4_ours_only_s1_best.pt
  p4_mix_s0_best.pt
  p2_c6_s1_best.pt
  p1_tiles_neg_best.pt
  yolo26m_seg_custom_best.pt
)
W="${CANDIDATES[$I]}"
TAG="$(basename "$W" _best.pt)_v55"
OUT="$PROJECT_DIR/results/eval_$TAG"

export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/$W"
[ -f "$YOLO26_SEG_WEIGHTS" ] || { echo "ОШИБКА: нет $YOLO26_SEG_WEIGHTS"; exit 1; }

echo "==========================================================="
echo " Job:   ${SLURM_JOB_ID} на $(hostname)"
echo " Веса:  $YOLO26_SEG_WEIGHTS"
echo " Тег:   $TAG"
echo "==========================================================="

# Страховка от повторения самой ошибки, ради которой затеян пересчёт.
python - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "metrics"); sys.path.insert(0, "launcher")
from extract_method_metrics import discover_pairs
from method_scripts.yolo26_seg.postprocess import InstancePostprocessor as P
pairs, _ = discover_pairs(Path("/mnt/project/perun26011508/datasets/Dataset/!masks_for_training"))
budget_mb = P.MASK_STACK_BUDGET_BYTES // 1_000_000
print("пар найдено: %d | бюджет масок: %d МБ" % (len(pairs), budget_mb))
assert len(pairs) == 55, "ожидалось 55 пар, код на кластере отстал"
assert budget_mb >= 2000, "бюджет масок мал — маски будут считаться в пониженном разрешении"
print("проверка пройдена")
PY

START=$(date +%s)
python -u tools/eval_cv.py \
    --methods yolo26_seg --folds 5 --device auto \
    --dataset-root "$D" --out-root "$OUT"
END=$(date +%s)
echo
echo "=== ГОТОВО ($TAG) за $(( (END-START)/60 )) мин ==="
