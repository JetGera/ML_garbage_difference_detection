#!/bin/bash
# P61: samoučenie (noisy student). Učiteľ = model foldu z P27 (scény foldu nevidel) označí snímky
# z externých sád CLICK / Wade / pLitter, ich vlastné anotácie sa zahodia (tools/make_pseudo_labels.py:
# istota >= 0,5, snímky s nejasnou inštanciou 0,25–0,5 vynechané, najviac 700 snímok ≈ 15 % mixu,
# ako recept „cap“ z P41). Študent = recept p16_full (naše dlaždice foldu + DWSD + BePLi) + pseudo,
# rovnaký sid ako učiteľ. Porovnanie: P33 prepočet P27 (IoU 0.611), párovo tools/compare_cv_recipes.py.
# Zrútený tréning (najlepšia epocha <= 15) sa opakuje so sidom +10.
#
#   sbatch --array=0-4%2 ~/dp/jobs/p61_self_train.sh

#SBATCH --job-name=p61_self
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"
export PYTHONIOENCODING=utf-8

K=$SLURM_ARRAY_TASK_ID
SEEDS=(1 2 0 0 0)                 # sidy učiteľov P27, ktoré dali IoU 0.611 (jobs/p33_eval_pp.sh)
SEED="${1:-${SEEDS[$K]}}"
SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
FOLDS="$HOME/dp/projekt/results/cv/folds.json"
EXT="$PROJECT_DIR/datasets/external"
RUNS="$PROJECT_DIR/results/runs"
W="$PROJECT_DIR/weights"
TEACHER="$W/p27_cv_fold${K}_p16full_s${SEEDS[$K]}_best.pt"
export YOLO26_HUGE_FILTER=0
export YOLO26_LARGE_BLOB_FILTERS=0
[ -f "$TEACHER" ] || { echo "CHYBA: chýba učiteľ $TEACHER"; exit 1; }
for X in "$EXT/dwsd_yolo" "$EXT/bepli_yolo" "$EXT/click_yolo" "$EXT/wade_yolo" "$EXT/plitter_yolo"; do
    [ -d "$X/images/train" ] || { echo "CHYBA: chýba $X"; exit 1; }
done

mapfile -t EXCLUDE < <(python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1], encoding='utf-8'))['folds'][int(sys.argv[2])]['folders']))" "$FOLDS" "$K")
echo "=== P61 fold $K | sid $SEED | učiteľ $(basename "$TEACHER") | vynechané scény: ${EXCLUDE[*]} | $(hostname) ==="

CV="$PROJECT_DIR/datasets/cv"
OURS="$CV/fold${K}_tiles"
NAME="p61_cv_fold${K}_self_s${SEED}"
PSEUDO="$CV/fold${K}_pseudo_s${SEED}"
MIX="$CV/fold${K}_mix_self_s${SEED}"
[ -f "$OURS/data.yaml" ] || { echo "CHYBA: chýbajú dlaždice foldu: $OURS"; exit 1; }

python -u tools/make_pseudo_labels.py --weights "$TEACHER" --out "$PSEUDO" --max-images 700 --seed "$K" \
    --source "$EXT/click_yolo/images/train" --source "$EXT/wade_yolo/images/train" \
    --source "$EXT/plitter_yolo/images/train"
mkdir -p "$PROJECT_DIR/results/p61"
cp "$PSEUDO/pseudo_stats.json" "$PROJECT_DIR/results/p61/fold${K}_pseudo_stats.json"

rm -rf "$MIX"
for sp in train val; do mkdir -p "$MIX/images/$sp" "$MIX/labels/$sp"; done
for SRCSET in "$OURS" "$EXT/dwsd_yolo" "$EXT/bepli_yolo" "$PSEUDO"; do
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

train() {
    python -u tools/run_yolo_custom_train_v2.py \
        --data "$MIX/data.yaml" \
        --weights "$W/yolo26l-seg.pt" --model "$W/yolo26l-seg.pt" \
        --project "$RUNS" --name "$1" \
        --epochs 60 --batch 16 --imgsz 1280 \
        --workers "$SLURM_CPUS_PER_TASK" --device 0 \
        --optimizer SGD --lr0 0.01 --seed "$2"
}
best_epoch() { awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {print e+0}' "$RUNS/$1/results.csv"; }

train "$NAME" "$SEED"
E=$(best_epoch "$NAME")
echo "najlepšia epocha: $E"
if [ "$E" -le 15 ]; then
    SEED=$((SEED + 10)); NAME="p61_cv_fold${K}_self_s${SEED}"
    echo "zrútený tréning -> opakujem so sidom $SEED"
    train "$NAME" "$SEED"
    echo "najlepšia epocha (opakovanie): $(best_epoch "$NAME")"
fi
BEST="$RUNS/$NAME/weights/best.pt"
[ -f "$BEST" ] || { echo "CHYBA: tréning nevytvoril $BEST"; exit 1; }
cp "$BEST" "$W/${NAME}_best.pt"
rm -rf "$MIX" "$PSEUDO"

export YOLO26_SEG_WEIGHTS="$W/${NAME}_best.pt"
python -u tools/eval_cv.py --methods yolo26_seg --folds 5 --device auto \
    --dataset-root "$SRC" --out-root "$PROJECT_DIR/results/eval_$NAME"
echo "hotovo: $NAME"
