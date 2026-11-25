#!/bin/bash
# P47: dotrénovanie hotového modelu foldu p16_full (P27, sidy ako P33) na našich dlaždiciach + CLICK Trash.
#
# P38 pridal CLICK do mixu od COCO (0.582 proti 0.611, p 0.85). Tu sa nezačína od nuly: model
# foldu p16 sa krátko doučí na našich dlaždiciach foldu (~500) + CLICK (1126, CC BY), malé lr,
# 30 epoch, val len naše. Otázka: posunie blízka doména (zem, tráva, lístie z mobilu) už hotový
# detektor bez straty toho, čo vie z DWSD/BePLi. Porovnanie: p16 CV 0.611 (P33).
#
#   sbatch --array=0-4 ~/dp/jobs/p47_ft_click.sh [sid] [lr0]

#SBATCH --job-name=p47_ftc
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"

SEED="${1:-0}"
LR="${2:-0.002}"
K="${SLURM_ARRAY_TASK_ID:-0}"
SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
FOLDS="$HOME/dp/projekt/results/cv/folds.json"
EXT="$PROJECT_DIR/datasets/external"
CV="$PROJECT_DIR/datasets/cv"
RUNS="$PROJECT_DIR/results/runs"
export YOLO26_HUGE_FILTER=0
export YOLO26_LARGE_BLOB_FILTERS=0
P16_SEED=0; case "$K" in 0) P16_SEED=1 ;; 1) P16_SEED=2 ;; esac
START="$PROJECT_DIR/weights/p27_cv_fold${K}_p16full_s${P16_SEED}_best.pt"
[ -f "$START" ] || { echo "CHYBA: chýba $START"; exit 1; }
[ -d "$EXT/click_yolo/images/train" ] || { echo "CHYBA: chýba CLICK"; exit 1; }

# Skopíruje jednu YOLO sadu (images/train + labels/train) do cieľa.
add_set() {  # $1 zdroj, $2 cieľ
    cp "$1"/images/train/* "$2/images/train/"
    cp "$1"/labels/train/* "$2/labels/train/" 2>/dev/null || true
}
write_yaml() {  # $1 koreň mixu
    python - "$1" <<'PY'
import sys, yaml
from pathlib import Path
root = Path(sys.argv[1])
(root / "data.yaml").write_text(yaml.safe_dump({
    "path": str(root), "train": "images/train", "val": "images/val",
    "names": {0: "trash"}}, sort_keys=False), encoding="utf-8")
print(f"mix: train {len(list((root / 'images/train').iterdir()))}, val {len(list((root / 'images/val').iterdir()))}")
PY
}
fold_checks() {  # naše dlaždice foldu K nesmú obsahovať scény foldu
    mapfile -t EXCLUDE < <(python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1], encoding='utf-8'))['folds'][int(sys.argv[2])]['folders']))" "$FOLDS" "$K")
    OURS="$CV/fold${K}_tiles"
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
    echo "vynechané scény foldu $K: ${EXCLUDE[*]}"
}
train() {  # $1 data.yaml, $2 meno, $3 štartové váhy, $4 epochy, $5 lr0
    python -u tools/run_yolo_custom_train_v2.py \
        --data "$1" --weights "$3" --model "$3" \
        --project "$RUNS" --name "$2" \
        --epochs "$4" --batch 16 --imgsz 1280 \
        --workers "$SLURM_CPUS_PER_TASK" --device 0 \
        --optimizer SGD --lr0 "$5" --seed "$SEED"
    BEST="$RUNS/$2/weights/best.pt"
    [ -f "$BEST" ] || { echo "CHYBA: tréning nevytvoril $BEST"; exit 1; }
    awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "najlepší mAP50(M)=%.4f v epoche %s\n", m, e}' "$RUNS/$2/results.csv"
}
evaluate() {  # $1 meno
    export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/${1}_best.pt"
    python -u tools/eval_cv.py --methods yolo26_seg --folds 5 --device auto \
        --dataset-root "$SRC" --out-root "$PROJECT_DIR/results/eval_$1"
}

echo "=== P47 fold $K | sid $SEED | lr $LR | štart $START | $(hostname) ==="
fold_checks
LRTAG="${LR/./}"
NAME="p47_cv_fold${K}_ftclick_lr${LRTAG}_s${SEED}"
MIX="$CV/fold${K}_p47_lr${LRTAG}_s${SEED}"
rm -rf "$MIX"; for sp in train val; do mkdir -p "$MIX/images/$sp" "$MIX/labels/$sp"; done
add_set "$OURS" "$MIX"
add_set "$EXT/click_yolo" "$MIX"
cp "$OURS"/images/val/* "$MIX/images/val/"
cp "$OURS"/labels/val/* "$MIX/labels/val/" 2>/dev/null || true
write_yaml "$MIX"
train "$MIX/data.yaml" "$NAME" "$START" 30 "$LR"
cp "$RUNS/$NAME/weights/best.pt" "$PROJECT_DIR/weights/${NAME}_best.pt"
rm -rf "$MIX"
evaluate "$NAME"
