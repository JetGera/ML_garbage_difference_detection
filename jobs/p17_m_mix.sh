#!/bin/bash
# P17: veľkosť `m` + externé dáta — kombinácia dvoch jediných záverov,
# ktoré prežili overenie štyrmi sidmi.
#
# Čo overenie vydržalo a čo nie:
#   VYDRŽALO — pri 4 sidoch je `m` najlepšia a najstabilnejšia veľkosť
#               (0.5852 ±0.054 oproti 0.4687 ±0.236 u `l`).
#   NEVYDRŽALO — «DWSD znižuje rozptyl 10-krát». Merané to bolo na dvoch sidoch
#               modelu `l` (rozptyl 0.004). Pri štyroch sidoch tej istej myšlienky na
#               opravených dátach (P13) je rozptyl 0.077 a priemer 0.5661 —
#               horšie než u `m` úplne bez externých dát.
#
# Všetky behy s DWSD doteraz išli na modeli `l`, teda efekt dát sa meral
# na najnestabilnejšej veľkosti. Tu sa externé dáta overujú na `m`, kde
# je šum trénovania trikrát menší a rozdiel vôbec možno vidieť.
#
# Štyri sidy sú povinné: dva sidy v tomto projekte dali nesprávnu odpoveď trikrát.
#
#   sbatch --array=0-3%2 ~/dp/jobs/p17_m_mix.sh

#SBATCH --job-name=p17_m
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

SEED="${SLURM_ARRAY_TASK_ID:-0}"
MIX="$PROJECT_DIR/datasets/mix_v2_dwsd"
RUNS="$PROJECT_DIR/results/runs"
NAME="p17_m_s${SEED}"

[ -f "$MIX/data.yaml" ] || { echo "CHYBA: chýba $MIX/data.yaml (zostavuje sa v p13_mix_v2.sh)"; exit 1; }

# Štartovacie váhy — náš checkpoint veľkosti m dotrénovaný na TACO, ako v P2/P3.
# Tým `m` dostáva rovnakú výhodu ako pri porovnaní veľkostí, preto sú čísla porovnateľné.
START="$PROJECT_DIR/weights/yolo26m_seg_taco_best.pt"
[ -f "$START" ] || START="$PROJECT_DIR/weights/yolo26m-seg.pt"

echo "=== $NAME | sada: $MIX/data.yaml | štart: $(basename "$START") ==="
python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$MIX/data.yaml" \
    --weights "$START" --model "$START" \
    --project "$RUNS" --name "$NAME" \
    --epochs 80 --batch 16 --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0 \
    --optimizer SGD --lr0 0.01 --seed "$SEED"

BEST="$RUNS/$NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
    awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "najlepší mAP50(M)=%.4f na epoche %s\n", m, e}' \
        "$RUNS/$NAME/results.csv"
fi
