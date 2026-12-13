#!/bin/bash
# P10: syntetické scény z banky inštancií — dáta bez nových fotografií.
#
# Zdôvodnenie. Jediné dva faktory s dokázaným prínosom sú DÁTA:
#   negatívy z "po"         IoU 0.2962 -> 0.4687  (+0.173)
#   externý DWSD            priemer rovnaký, ale rozptyl medzi sidmi klesol 10-krát
# Nových fotiek a masiek nebude, preto tretí zdroj dát je syntéza z už existujúcich:
# 445 inštancií smetí, vystrihnutých podľa ručných masiek, sa vlepuje do overene čistých
# snímok "po". Maska je známa zo zostrojenia, zarovnanie netreba (na rozdiel od
# opačného smeru, kde paralaxa po homografii dosahuje 440 px).
#
# Mriežka: 4 varianty x 4 sidy = 16 behov, limit 4 uzly.
#   0 syntetických scén (kontrola) / 100 / 200 / 400
#
#   sbatch --array=0-15%4 ~/dp/jobs/p10_synthetic.sh [epoch] [batch]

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

# Pozičné argumenty, a nie --export: SLURM na PERUN odpovedá na
# --export=ALL,VAR=... stavom "user env retrieval failed requeued held".
COUNTS=(0 100 200 400)
# Variant sa mení rýchlejšie než sid: pri `%4` bežia naraz štyri RÔZNE varianty,
# a nie štyri sidy jedného. Tak súbežné úlohy nezdieľajú ani jeden adresár.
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

echo "=== variant: $COUNT syntetických scén, sid $SEED ==="

# Príprava dát je vynesená do p10a_prep.sh a musí byť vykonaná PRED týmto poľom.
# Vnútri poľa ju robiť nemožno: pri `%4` štyri súbežné úlohy sú jeden a ten
# istý variant s rôznymi sidmi, a všetky štyri by sa pustili budovať jeden adresár.
if [ ! -f "$DS/data.yaml" ]; then
    echo "CHYBA: chýba $DS/data.yaml — najprv spustite p10a_prep.sh"
    exit 1
fi

TR=$(ls "$DS/images/train" | wc -l)
SY=$(ls "$DS/images/train" | grep -c "^synth__" || true)
SY_VAL=$(ls "$DS/images/val" | grep -c "^synth__" || true)
echo "train: $TR (syntetických $SY), val: $(ls "$DS/images/val" | wc -l)"
if [ "$SY_VAL" -ne 0 ]; then
    echo "CHYBA: $SY_VAL syntetických dlaždíc vo val — únik splitu"
    exit 1
fi

echo
echo "=== trénovanie ==="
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
echo "=== HOTOVO za $(( (END-START)/60 )) min ==="
BEST="$RUNS/$RUN_NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    cp "$BEST" "$PROJECT_DIR/weights/${RUN_NAME}_best.pt"
    ls -lh "$PROJECT_DIR/weights/${RUN_NAME}_best.pt"
fi
