#!/bin/bash
# P9: pretrénované ChangeFormer a Siamese U-Net cez SPOLOČNÝ protokol eval_cv.
#
# Prečo je to povinné: P7 dal ChangeFormeru IoU 0.597 oproti 0.220 u nepretrénovaného,
# ale 0.597 je namerané na VLASTNEJ validácii metódy (448x448, vlastný split),
# a 0.5933 u detektora — na plných 12-Mpx scénach cez eval_cv s 5-fold CV.
# Porovnávať tieto čísla v kapitole 5 nemožno. Tu sa obe metódy prepúšťajú presne
# tým istým protokolom ako detektor, na tých istých 52 pároch.
#
# Váhy sa dosadzujú cez prostredie (CHANGEFORMER_WEIGHTS / SIAMESE_UNET_WEIGHTS),
# konfigurácie na klastri sa neupravujú.
#
#   sbatch --array=0-3%2 ~/dp/jobs/p9_cd_eval.sh
#   sbatch --array=0-0 ~/dp/jobs/p9_cd_eval.sh 3      # kontrola na 3 pároch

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

# Adresáre behov P7 nesú v názve časovú značku a hash, preto hľadáme podľa šablóny,
# a nie podľa pevnej cesty: opätovné spustenie P7 by zmenilo cestu a skript by ticho vzal staré váhy.
find_run() {
    find "$CD" -maxdepth 1 -type d -name "*__$1__*" 2>/dev/null | sort | tail -1
}

case $I in
  0) METHOD=changeformer;  RUN=cf_base; ENVVAR=CHANGEFORMER_WEIGHTS ;;
  1) METHOD=changeformer;  RUN=cf_big;  ENVVAR=CHANGEFORMER_WEIGHTS ;;
  2) METHOD=siamese_unet;  RUN=su_base; ENVVAR=SIAMESE_UNET_WEIGHTS ;;
  3) METHOD=siamese_unet;  RUN=su_big;  ENVVAR=SIAMESE_UNET_WEIGHTS ;;
  *) echo "žiadna taká úloha"; exit 0 ;;
esac

RUN_DIR="$(find_run "$RUN")"
if [ -z "$RUN_DIR" ] || [ ! -f "$RUN_DIR/best.pt" ]; then
    echo "CHYBA: nenašiel som best.pt pre beh $RUN v $CD"
    ls -d "$CD"/*/ 2>/dev/null
    exit 1
fi
WEIGHTS="$RUN_DIR/best.pt"
export "$ENVVAR=$WEIGHTS"
OUT="$PROJECT_DIR/results/eval_$RUN"

echo "==========================================================="
echo " Job:     ${SLURM_JOB_ID} na $(hostname)"
echo " Metóda:  $METHOD  (beh $RUN)"
echo " Váhy:    $WEIGHTS"
echo " Cez:     $ENVVAR"
echo " Dáta:    $DATASET_ROOT"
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
echo "=== HOTOVO za $(( (END-START)/60 )) min ==="
echo "Porovnávať s detektorom: p2_c6_s1 IoU 0.5933, p4_mix_s0 0.6191, p4_ours_only_s1 0.6603"
