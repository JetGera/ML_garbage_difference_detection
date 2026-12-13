#!/bin/bash
# P7: pretrénovanie metód porovnávania na našich dátach.
#
# Prečo, ak ich kvalita je zjavne nižšia (IoU 0.220 a 0.087 oproti 0.593 u detektora):
# kapitola o porovnaní metód vyžaduje ROVNAKÉ PODMIENKY. Teraz je detektor natrénovaný na našich
# 573 dlaždiciach, a change-detection — na cudzích checkpointoch. Takto porovnávať je nečestné,
# a recenzent si to všimne ako prvé.
#
# Parametre sú zväčšené oproti predchádzajúcim: batch 2 -> 8 a image-size 448 -> 640,
# na H200 je pamäte dosť, a predchádzajúce hodnoty boli prispôsobené 8 GB notebooku.
#
#   sbatch --array=0-3%2 ~/dp/jobs/p7_changedetect.sh

#SBATCH --job-name=p7_cd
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
mkdir -p "$HOME/dp/jobs/logs"
cd "$HOME/dp/projekt"

I=$SLURM_ARRAY_TASK_ID
D="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
OUT="$PROJECT_DIR/results/runs_cd"
CD_PAIRS="$PROJECT_DIR/datasets/cd_pairs"
mkdir -p "$OUT"

# 2 metódy x 2 konfigurácie (predchádzajúca a zväčšená).
case $I in
  0) M=changeformer; NAME=cf_base; ARGS="--image-size 448 --batch-size 2 --epochs 24" ;;
  1) M=changeformer; NAME=cf_big;  ARGS="--image-size 640 --batch-size 8 --epochs 60" ;;
  2) M=siamese;      NAME=su_base; ARGS="--image-size 448 --batch-size 2 --epochs 24" ;;
  3) M=siamese;      NAME=su_big;  ARGS="--image-size 640 --batch-size 8 --epochs 60" ;;
  *) echo "žiadna taká úloha"; exit 0 ;;
esac

echo "=== $M / $NAME: $ARGS ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Metódy berú dáta rôzne: changeformer skenuje priečinky scén priamo,
# siamese číta pripravený index.csv s vystrihnutými pármi (lokálne má 443 MB).
# Páry zostavujeme na klastri, a neprenášame ich po sieti.
if [ "$M" = "siamese" ]; then
    if [ ! -f "$CD_PAIRS/index.csv" ]; then
        echo "--- zostavujem páry pre siamese (index.csv chýba) ---"
        python -u "$HOME/dp/projekt/tools/build_custom_cd_pairs.py" \
            --src-root "$D" --out-root "$CD_PAIRS" --train 0.8 --val 0.1
    fi
    if [ ! -f "$CD_PAIRS/index.csv" ]; then
        echo "CHYBA: index.csv sa nezostavil"
        exit 1
    fi
    wc -l < "$CD_PAIRS/index.csv" | xargs echo "riadkov v index.csv:"
    SCRIPT=launcher/train_siamese_unet_cd.py
    DATA_ARG="--index-csv $CD_PAIRS/index.csv"
else
    SCRIPT=launcher/train_changeformer_cd.py
    DATA_ARG="--dataset-root $D"
fi

if [ ! -f "$SCRIPT" ]; then
    echo "CHYBA: chýba $SCRIPT"
    exit 1
fi

START=$(date +%s)
python -u "$SCRIPT" $DATA_ARG --output-root "$OUT" --run-name "$NAME" $ARGS 2>&1 | tail -60
END=$(date +%s)

echo
echo "=== HOTOVO za $(( (END-START)/60 )) min ==="
find "$OUT/$NAME" -name "*.pt" -newermt "-5 hours" 2>/dev/null | head -3
