#!/bin/bash
# P9: переобученные ChangeFormer и Siamese U-Net через ОБЩИЙ протокол eval_cv.
#
# Зачем обязательно: P7 дал ChangeFormer IoU 0.597 против 0.220 у необученного,
# но 0.597 измерено на СОБСТВЕННОЙ валидации метода (448x448, свой сплит),
# а 0.5933 у детектора — на полных 12-Мп сценах через eval_cv с 5-fold CV.
# Сравнивать эти числа в главе 5 нельзя. Здесь оба метода прогоняются ровно
# тем же протоколом, что и детектор, на тех же 52 парах.
#
# Веса подставляются через окружение (CHANGEFORMER_WEIGHTS / SIAMESE_UNET_WEIGHTS),
# конфиги на кластере не правятся.
#
#   sbatch --array=0-3%2 ~/dp/jobs/p9_cd_eval.sh
#   sbatch --array=0-0 ~/dp/jobs/p9_cd_eval.sh 3      # проверка на 3 парах

#SBATCH --job-name=p9_cdeval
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
cd "$HOME/dp/projekt"

I="${SLURM_ARRAY_TASK_ID:-0}"
MAX_PAIRS="${1:-}"
CD="$PROJECT_DIR/results/runs_cd"
DATASET_ROOT="$PROJECT_DIR/datasets/Dataset/!masks_for_training"

# Каталоги прогонов P7 несут в имени метку времени и хеш, поэтому ищем по шаблону,
# а не по фиксированному пути: перезапуск P7 сменил бы путь и скрипт молча взял бы старые веса.
find_run() {
    find "$CD" -maxdepth 1 -type d -name "*__$1__*" 2>/dev/null | sort | tail -1
}

case $I in
  0) METHOD=changeformer;  RUN=cf_base; ENVVAR=CHANGEFORMER_WEIGHTS ;;
  1) METHOD=changeformer;  RUN=cf_big;  ENVVAR=CHANGEFORMER_WEIGHTS ;;
  2) METHOD=siamese_unet;  RUN=su_base; ENVVAR=SIAMESE_UNET_WEIGHTS ;;
  3) METHOD=siamese_unet;  RUN=su_big;  ENVVAR=SIAMESE_UNET_WEIGHTS ;;
  *) echo "нет такой задачи"; exit 0 ;;
esac

RUN_DIR="$(find_run "$RUN")"
if [ -z "$RUN_DIR" ] || [ ! -f "$RUN_DIR/best.pt" ]; then
    echo "ОШИБКА: не нашёл best.pt для прогона $RUN в $CD"
    ls -d "$CD"/*/ 2>/dev/null
    exit 1
fi
WEIGHTS="$RUN_DIR/best.pt"
export "$ENVVAR=$WEIGHTS"
OUT="$PROJECT_DIR/results/eval_$RUN"

echo "==========================================================="
echo " Job:     ${SLURM_JOB_ID} на $(hostname)"
echo " Метод:   $METHOD  (прогон $RUN)"
echo " Веса:    $WEIGHTS"
echo " Через:   $ENVVAR"
echo " Данные:  $DATASET_ROOT"
echo "==========================================================="

ARGS=""
[ -n "$MAX_PAIRS" ] && ARGS="--max-pairs $MAX_PAIRS"

START=$(date +%s)
python -u tools/eval_cv.py \
    --methods "$METHOD" \
    --folds 5 \
    --device auto \
    --dataset-root "$DATASET_ROOT" \
    --out-root "$OUT" \
    $ARGS
END=$(date +%s)

echo
echo "=== ГОТОВО за $(( (END-START)/60 )) мин ==="
echo "Сравнивать с детектором: p2_c6_s1 IoU 0.5933, p4_mix_s0 0.6191, p4_ours_only_s1 0.6603"
