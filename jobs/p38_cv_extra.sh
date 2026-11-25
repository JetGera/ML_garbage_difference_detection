#!/bin/bash
# P38: pomôžu ďalšie externé dáta? Recept `p16_full` (naše + DWSD + BePLi) + Wade-AI
# a/alebo pLitterStreet, krížová validácia po scénach na tých istých foldoch ako P24/P27.
#
# Prečo: najväčšia slabina detektora je poddetekcia kôp (kap. 8: maska 841 872 px, model
# našiel 14 259 → falošné „upratané“) a falošné nálezy (autá, scéna 28). Wade-AI má polygóny
# kôp odpadu na uliciach (Street View, mobil, web) a 333 snímok bez odpadu (autá, cesty);
# pLitterStreet má 13 000 snímok ulíc z auta s obdĺžnikmi drobného odpadu (masky zo SAM).
#
# Varianty ($1): wade | plitter | both. Sid ($2, predvolene 0).
# Porovnanie: P33 prepočet P27 (rovnaký kód a filtre) — p16 v krížovej validácii IoU 0.611.
# Zrútený tréning (najlepšia epocha <= 15) sa opakuje so sidom 1, ako v P27.
#
#   sbatch --array=0-4%4 ~/dp/jobs/p38_cv_extra.sh wade
#   sbatch --array=0-4%4 ~/dp/jobs/p38_cv_extra.sh plitter

#SBATCH --job-name=p38_cvx
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"

K=$SLURM_ARRAY_TASK_ID
VARIANT="${1:?variant: wade|plitter|both|click}"
SEED="${2:-0}"
SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
FOLDS="$HOME/dp/projekt/results/cv/folds.json"
EXT="$PROJECT_DIR/datasets/external"
RUNS="$PROJECT_DIR/results/runs"
export YOLO26_HUGE_FILTER=0
export YOLO26_LARGE_BLOB_FILTERS=0

case "$VARIANT" in
  wade)    EXTRA=("$EXT/wade_yolo") ;;
  plitter) EXTRA=("$EXT/plitter_yolo") ;;
  both)    EXTRA=("$EXT/wade_yolo" "$EXT/plitter_yolo") ;;
  click)   EXTRA=("$EXT/click_yolo") ;;   # CLICK Trash (telefón, pôda/tráva/štrk, ručne opravené masky)
  *) echo "CHYBA: neznámy variant $VARIANT"; exit 1 ;;
esac
for X in "$EXT/dwsd_yolo" "$EXT/bepli_yolo" "${EXTRA[@]}"; do
    [ -d "$X/images/train" ] || { echo "CHYBA: chýba $X"; exit 1; }
done
[ -f "$FOLDS" ] || { echo "CHYBA: chýba $FOLDS"; exit 1; }

mapfile -t EXCLUDE < <(python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1], encoding='utf-8'))['folds'][int(sys.argv[2])]['folders']))" "$FOLDS" "$K")
echo "=== P38 $VARIANT | fold $K | sid $SEED | vynechané scény: ${EXCLUDE[*]} | $(hostname) ==="

CV="$PROJECT_DIR/datasets/cv"
OURS="$CV/fold${K}_tiles"
NAME="p38_cv_fold${K}_${VARIANT}_s${SEED}"
MIX="$CV/fold${K}_mix_${VARIANT}_s${SEED}"
[ -f "$OURS/data.yaml" ] || { echo "CHYBA: chýbajú dlaždice foldu z P24/P27: $OURS"; exit 1; }
python - "$OURS" "${EXCLUDE[@]}" <<'PY'
import sys
from pathlib import Path
root, excluded = Path(sys.argv[1]), sys.argv[2:]
names = [p.name for p in (root / "images").rglob("*.jpg")]
leaks = [n for n in names if any(n.startswith(f"{e}__") for e in excluded)]
print(f"dlaždíc: {len(names)}, zo scén foldu: {len(leaks)}")
sys.exit(1 if leaks or not names else 0)
PY

rm -rf "$MIX"
for sp in train val; do mkdir -p "$MIX/images/$sp" "$MIX/labels/$sp"; done
for SRCSET in "$OURS" "$EXT/dwsd_yolo" "$EXT/bepli_yolo" "${EXTRA[@]}"; do
    cp "$SRCSET"/images/train/* "$MIX/images/train/"
    cp "$SRCSET"/labels/train/* "$MIX/labels/train/" 2>/dev/null || true
done
cp "$OURS"/images/val/* "$MIX/images/val/"
cp "$OURS"/labels/val/* "$MIX/labels/val/" 2>/dev/null || true
python - "$MIX" <<'PY'
import sys, yaml
from pathlib import Path
root = Path(sys.argv[1])
(root / "data.yaml").write_text(yaml.safe_dump({
    "path": str(root), "train": "images/train", "val": "images/val",
    "names": {0: "trash"}}, sort_keys=False), encoding="utf-8")
print(f"mix: train {len(list((root / 'images/train').iterdir()))}, val {len(list((root / 'images/val').iterdir()))}")
PY

python -u tools/run_yolo_custom_train_v2.py \
    --data "$MIX/data.yaml" \
    --weights "$PROJECT_DIR/weights/yolo26l-seg.pt" \
    --model "$PROJECT_DIR/weights/yolo26l-seg.pt" \
    --project "$RUNS" --name "$NAME" \
    --epochs 60 --batch 16 --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0 \
    --optimizer SGD --lr0 0.01 --seed "$SEED"

BEST="$RUNS/$NAME/weights/best.pt"
[ -f "$BEST" ] || { echo "CHYBA: tréning nevytvoril $BEST"; exit 1; }
cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "najlepší mAP50(M)=%.4f v epoche %s\n", m, e}' "$RUNS/$NAME/results.csv"
rm -rf "$MIX"

export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/${NAME}_best.pt"
python -u tools/eval_cv.py --methods yolo26_seg --folds 5 --device auto \
    --dataset-root "$SRC" --out-root "$PROJECT_DIR/results/eval_$NAME"
