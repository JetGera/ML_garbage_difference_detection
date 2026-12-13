#!/bin/bash
# P3: porovnanie veľkostí modelu m / l / x na najlepších nastaveniach z P2.
#
# Predtým sa tento experiment považoval za nerealizovateľný: na RTX 4060 (8 GB) sa model x
# trénoval len s batch 2 pri 91 % zaplnenej pamäti a bol 2.2-krát pomalší
# na inferencii. Na H200 (141 GB) je obmedzenie úplne zrušené.
#
# Nastavenia sú prevzaté od víťaza P2 (SGD lr 0.01) — prenášame ich na iné veľkosti,
# a neprehľadávame odznova: najprv treba pochopiť, či veľkosť vôbec niečo dáva.
#
# 3 veľkosti x 2 sidy = 6 behov, %3 aby ostal slot pre iné úlohy.
#
#   sbatch --array=0-5%3 ~/dp/jobs/p3_sizes.sh
#   sbatch --array=0-5%3 ~/dp/jobs/p3_sizes.sh tiles_v1_neg 80 AdamW 0.002

#SBATCH --job-name=p3_sizes
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

DATASET="${1:-tiles_v1_neg}"
EPOCHS="${2:-80}"
OPT="${3:-SGD}"
LR="${4:-0.01}"
I=$SLURM_ARRAY_TASK_ID

SIZES=(m l x)
SIZE_I=$(( I / 2 ))
SEED=$(( I % 2 ))
SZ="${SIZES[$SIZE_I]}"

# Batch podľa veľkosti: H200 má 141 GB, ale x je trojnásobne ťažší na parametre (70.7M oproti 27.1M).
case "$SZ" in
    m) BATCH=16 ;;
    l) BATCH=16 ;;
    x) BATCH=8  ;;
esac

# Pre m štartujeme z dotrénovaného TACO checkpointu (ako v P1/P2).
# Pre l a x takého checkpointu nie je — berieme základné váhy Ultralytics.
if [ "$SZ" = "m" ]; then
    WEIGHTS="$PROJECT_DIR/weights/yolo26m_seg_taco_best.pt"
    MODEL_ARG=""
else
    WEIGHTS="$PROJECT_DIR/weights/yolo26${SZ}-seg.pt"
    MODEL_ARG="--model $PROJECT_DIR/weights/yolo26${SZ}-seg.pt"
fi

NAME="p3_${SZ}_s${SEED}"
echo "==========================================================="
echo " array $I -> veľkosť $SZ, sid $SEED, batch $BATCH"
echo " optimizer=$OPT lr0=$LR epochs=$EPOCHS"
echo " štart z: $WEIGHTS"
echo " beh: $NAME"
echo "==========================================================="
[ -f "$WEIGHTS" ] || { echo "CHYBA: chýba $WEIGHTS"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

START=$(date +%s)
python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$PROJECT_DIR/datasets/$DATASET/data.yaml" \
    --weights "$WEIGHTS" $MODEL_ARG \
    --project "$PROJECT_DIR/results/runs" --name "$NAME" \
    --epochs "$EPOCHS" --batch "$BATCH" --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0 \
    --optimizer "$OPT" --lr0 "$LR" --seed "$SEED"
END=$(date +%s)

echo
echo "=== HOTOVO za $(( (END-START)/60 )) min ==="
BEST="$PROJECT_DIR/results/runs/$NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
    ls -lh "$PROJECT_DIR/weights/${NAME}_best.pt" | awk '{print "  váhy:", $5, $9}'
    awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "  najlepší mAP50(M)=%.4f na epoche %s\n", m, e}' \
        "$PROJECT_DIR/results/runs/$NAME/results.csv"
fi
