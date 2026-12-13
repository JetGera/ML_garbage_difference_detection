#!/bin/bash
# P14: TensorRT engine — čo sa reálne podarilo zostaviť a koľko to dáva.
#
# História troch pokusov, kvôli ktorej je tento súbor napísaný takto:
#   1. dynamic=True, batch nezadaný  -> engine sa zostavil, ale profil prijímal JEDEN
#      obrázok. Všetkých 38 scén s dlaždicovaním padalo na IndexError, 17 malých prešlo;
#      v súhrne to vyzeralo ako «IoU 0.4997 (n=17)», teda ako strata kvality,
#      hoci dve tretiny dát sa jednoducho nespracovali.
#   2. dynamic=True, batch=4, workspace 8 GB  -> zostavenie zlyhalo: TensorRT si vyžiadal 8.59 GB.
#   3. dynamic=True, batch=4, workspace 32 GB -> zostavenie zlyhalo inak: pri dynamických
#      tvaroch a batchi 4 autotuner prechádza taktiky na 352 GB, čo nemá ani H200.
#
# Odtiaľ funkčná konfigurácia: FIXNÉ tvary, batch 1, a pipeline posiela dlaždice
# po jednej. Batching dlaždíc sa tým stráca, preto porovnávať treba nie s obyčajným
# behom .pt, ale s .pt v rovnakej konfigurácii — inak rozdiel nebude o TensorRT.
#
#   sbatch ~/dp/jobs/p14_engine.sh
#   sbatch ~/dp/jobs/p14_engine.sh p4_mix_s0_best.pt

#SBATCH --job-name=p14_engine
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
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
cd "$HOME/dp/projekt"
export YOLO_AUTOINSTALL=false

W="${1:-p4_mix_s0_best.pt}"
WORKSPACE="${2:-16}"
BASE="${W%.pt}"
EXPORT_DIR="$PROJECT_DIR/weights/export"
D="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
ENGINE="$EXPORT_DIR/${BASE}.engine"

cp -f "$PROJECT_DIR/weights/$W" "$EXPORT_DIR/$W"
rm -f "$ENGINE"

echo "=== zostavenie engine: fixné tvary, batch 1, pracovná oblasť $WORKSPACE GB ==="
python -u tools/export_backends.py --weights "$EXPORT_DIR/$W" \
    --formats engine --imgsz 1280 --batch 1 --no-dynamic --workspace "$WORKSPACE"

if [ ! -e "$ENGINE" ]; then
    echo "CHYBA: engine sa nezostavil — ďalej nie je čo merať"
    exit 1
fi

# Porovnávame dve konfigurácie, ktoré sa líšia IBA backendom.
for BACKEND in engine pt; do
    case "$BACKEND" in
        engine) M="$ENGINE" ;;
        pt)     M="$EXPORT_DIR/$W" ;;
    esac
    echo
    echo "=========================================================="
    echo "  $BACKEND, dlaždice po jednej   ($(du -h "$M" | cut -f1))"
    echo "=========================================================="
    YOLO26_SEG_WEIGHTS="$M" YOLO26_TILE_BATCH=1 python -u tools/benchmark_pipeline.py \
        --pairs-root "$D" --limit 8 --device cuda \
        --method yolo26_seg --no-artifacts 2>&1 \
        | grep -E "^detektor|SPOLU medián|minimum|maximum|CIEĽ:|VRAM špička|PAMÄŤ" | sed 's|^|    |'

    echo "  -- kvalita --"
    YOLO26_SEG_WEIGHTS="$M" YOLO26_TILE_BATCH=1 python -u tools/eval_cv.py \
        --methods yolo26_seg --folds 5 --device auto --dataset-root "$D" \
        --out-root "$PROJECT_DIR/results/eval_b1_$BACKEND" 2>&1 \
        | grep -E "yolo26_seg: IoU|POZOR|bez masky" | sed 's|^|    |'
done

echo
echo "Referenčné čísla .pt pri štandardnom batchi dlaždíc 4: IoU 0.6074, detektor 1242 ms."
echo "Ak engine nie je rýchlejší než .pt v rovnakej konfigurácii — TensorRT tomuto pipeline netreba."
