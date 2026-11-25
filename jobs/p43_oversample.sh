#!/bin/bash
# P43: pomôže vyšší podiel našich dlaždíc v recepte p16_full?
#
# V mixe p16_full (naše + DWSD + BePLi) tvoria naše dlaždice len ~11 % (≈500 z ≈4400). P38/P41
# ukázali, že ďalšie externé dáta nepomôžu a ich obmedzenie len odstráni škodu — hypotéza je, že
# model vidí naše scény príliš zriedka. Tu sa naše tréningové dlaždice foldu zopakujú R-krát
# (kópie s predponou r{i}_), externé ostávajú, val len naše (bez opakovania).
# ×3 → naše ~27 %, ×5 → ~38 % tréningu.
#
# Porovnanie: p16_full v krížovej validácii (P33) IoU 0.611, rovnaký tréning, kód a filtre.
# Zrútený tréning (najlepšia epocha <= 15) sa opakuje s ďalším sidom, ako v P27.
#
#   sbatch --array=0-4%3 ~/dp/jobs/p43_oversample.sh 3
#   sbatch --array=0-4%3 ~/dp/jobs/p43_oversample.sh 5

#SBATCH --job-name=p43_ovs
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
REPEAT="${1:?počet opakovaní našich dlaždíc, napr. 3}"
SEED="${2:-0}"
SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
FOLDS="$HOME/dp/projekt/results/cv/folds.json"
EXT="$PROJECT_DIR/datasets/external"
RUNS="$PROJECT_DIR/results/runs"
CV="$PROJECT_DIR/datasets/cv"
export YOLO26_HUGE_FILTER=0
export YOLO26_LARGE_BLOB_FILTERS=0

for X in "$EXT/dwsd_yolo" "$EXT/bepli_yolo"; do
    [ -d "$X/images/train" ] || { echo "CHYBA: chýba $X"; exit 1; }
done
mapfile -t EXCLUDE < <(python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1], encoding='utf-8'))['folds'][int(sys.argv[2])]['folders']))" "$FOLDS" "$K")
echo "=== P43 ×$REPEAT | fold $K | sid $SEED | vynechané scény: ${EXCLUDE[*]} | $(hostname) ==="

OURS="$CV/fold${K}_tiles"
NAME="p43_cv_fold${K}_x${REPEAT}_s${SEED}"
MIX="$CV/fold${K}_p43_x${REPEAT}_s${SEED}"
[ -f "$OURS/data.yaml" ] || { echo "CHYBA: chýbajú dlaždice foldu: $OURS"; exit 1; }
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
for SRCSET in "$EXT/dwsd_yolo" "$EXT/bepli_yolo"; do
    cp "$SRCSET"/images/train/* "$MIX/images/train/"
    cp "$SRCSET"/labels/train/* "$MIX/labels/train/" 2>/dev/null || true
done
python - "$OURS" "$MIX" "$REPEAT" <<'PY'
import shutil, sys
from pathlib import Path
ours, mix, rep = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
imgs = sorted((ours / "images/train").iterdir())
for i in range(rep):
    for im in imgs:
        shutil.copy2(im, mix / "images/train" / f"r{i}_{im.name}")
        lab = ours / "labels/train" / (im.stem + ".txt")
        if lab.exists():
            shutil.copy2(lab, mix / "labels/train" / f"r{i}_{lab.name}")
n_all = len(list((mix / "images/train").iterdir()))
print(f"naše {len(imgs)} × {rep} = {len(imgs) * rep} z {n_all} ({len(imgs) * rep / n_all:.0%})")
PY
cp "$OURS"/images/val/* "$MIX/images/val/"
cp "$OURS"/labels/val/* "$MIX/labels/val/" 2>/dev/null || true
python - "$MIX" <<'PY'
import sys, yaml
from pathlib import Path
root = Path(sys.argv[1])
(root / "data.yaml").write_text(yaml.safe_dump({
    "path": str(root), "train": "images/train", "val": "images/val",
    "names": {0: "trash"}}, sort_keys=False), encoding="utf-8")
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
