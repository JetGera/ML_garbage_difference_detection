#!/bin/bash
# P51: stabilita tréningu p16 v CV po scénach. Havária = jedna dávka s pretečením AMP zapíše NaN do
# bufferov BatchNorm; váhy sú v poriadku, ale každá ďalšia validácia dá 0 a best.pt zamrzne (nan_guard).
# Opakujú sa práve zrútené kombinácie fold/sid z P27/P50 tým istým receptom, líši sa len oprava:
#   orig   — bez zmeny (je havária deterministická?)
#   repair — YOLO_NAN_GUARD=repair: zlé buffery BN sa po dávke obnovia z poslednej zdravej kópie
#   fp32   — tréning bez AMP
#   sbatch --array=K ~/dp/jobs/p51_stable_p16.sh SEED TAG
#SBATCH --job-name=p51_stab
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
SEED="${1:?sid}"
TAG="${2:?orig|repair|fp32}"
EXTRA=()
case "$TAG" in
  orig) ;;
  repair) export YOLO_NAN_GUARD=repair ;;
  fp32) EXTRA=(--no-amp) ;;
  *) echo "CHYBA: neznámy TAG $TAG"; exit 1 ;;
esac
SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
FOLDS="$HOME/dp/projekt/results/cv/folds.json"
DWSD="$PROJECT_DIR/datasets/external/dwsd_yolo"
BEPLI="$PROJECT_DIR/datasets/external/bepli_yolo"
RUNS="$PROJECT_DIR/results/runs"
export YOLO26_HUGE_FILTER=0
export YOLO26_LARGE_BLOB_FILTERS=0

evaluate() {  # $1 = váhy, $2 = tag
    export YOLO26_SEG_WEIGHTS="$1"
    python -u tools/eval_cv.py --methods yolo26_seg --folds 5 --device auto \
        --dataset-root "$SRC" --out-root "$PROJECT_DIR/results/eval_$2"
}


[ -f "$FOLDS" ] || { echo "CHYBA: chýba $FOLDS"; exit 1; }
[ -f "$BEPLI/data.yaml" ] || { echo "CHYBA: BePLi nie je skonvertované"; exit 1; }
mapfile -t EXCLUDE < <(python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1], encoding='utf-8'))['folds'][int(sys.argv[2])]['folders']))" "$FOLDS" "$K")
echo "=== P51 $TAG | fold $K | sid $SEED | vynechané scény (${#EXCLUDE[@]}): ${EXCLUDE[*]} | $(hostname) ==="

CV="$PROJECT_DIR/datasets/cv"
OURS="$CV/fold${K}_tiles"
SFX=""; [ "$SEED" != "0" ] && SFX="_s$SEED"
MIX="$CV/fold${K}_mix_bepli_p51_${TAG}_s${SEED}"
NAME="p51_cv_fold${K}_${TAG}_s${SEED}"

if [ ! -f "$OURS/data.yaml" ]; then
    python -u tools/build_custom_yolo_dataset.py --tiles \
        --src-root "$SRC" --out-root "$OURS" \
        --train 0.8 --val 0.2 --empty-ratio 0.15 --after-negatives 300 \
        --exclude-dirs bonus "${EXCLUDE[@]}"
fi
# Kontrola úniku aj pri prevzatých dlaždiciach.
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
for SRCSET in "$OURS" "$DWSD" "$BEPLI"; do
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
    --optimizer SGD --lr0 0.01 --seed "$SEED" "${EXTRA[@]}"

BEST="$RUNS/$NAME/weights/best.pt"
[ -f "$BEST" ] || { echo "CHYBA: tréning nevytvoril $BEST"; exit 1; }
cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "najlepší mAP50(M)=%.4f v epoche %s\n", m, e}' "$RUNS/$NAME/results.csv"

evaluate "$PROJECT_DIR/weights/${NAME}_best.pt" "$NAME"
rm -rf "$MIX"
