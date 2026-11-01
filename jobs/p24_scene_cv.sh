#!/bin/bash
# P24 (úloha P19 v hpc_todo.md): krížová validácia detektora po scénach.
#
# Prečo: `eval_cv` nič nepreúčava — jeden checkpoint prejde všetkých 55 párov a 45 z nich
# je zo scén, na ktorých sa učil. Tu sa pre každý fold postaví tréningový set BEZ jeho
# scén, model sa naučí presne receptom nasadeného `p4_mix_s0` (parametre prečítané z jeho
# checkpointu: l, 80 epôch, 1280, SGD 0.01, cos_lr, copy_paste 0.3, scale 0.6, degrees 8,
# close_mosaic 20, seed 0; naše dlaždice + DWSD train, val len náš doménový) a IoU sa
# berie iba na scénach foldu. Úloha 5 je len ohodnotenie nasadeného modelu tým istým
# kódom a filtrami — pre párové porovnanie.
#
# Rozdelenie scén: results/cv/folds.json (tools/scene_folds.py, skupiny `25 bad` + `25 easy`).
#
#   sbatch --array=0-5%3 ~/dp/jobs/p24_scene_cv.sh

#SBATCH --job-name=p24_cv
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"

K=$SLURM_ARRAY_TASK_ID
# Sid ako prvý argument (predvolene 0 = pôvodné správanie aj cesty). Slúži na zopakovanie
# foldu, ktorého tréning sa zrútil (najlepšia epocha <= 15, pravidlo z 21.09.2026).
# Pri sid != 0 majú dlaždice aj mix vlastný adresár: súbežný beh by inak cez rm -rf
# zmazal dáta, z ktorých sa práve učí beh so sidom 0.
SEED="${1:-0}"
SFX=""; [ "$SEED" != "0" ] && SFX="_s$SEED"
SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
FOLDS="$HOME/dp/projekt/results/cv/folds.json"
EXT="$PROJECT_DIR/datasets/external/dwsd_yolo"
RUNS="$PROJECT_DIR/results/runs"
# Nasadené nastavenie filtrov (od 26.09.2026), výslovne.
export YOLO26_HUGE_FILTER=0
export YOLO26_LARGE_BLOB_FILTERS=0

evaluate() {  # $1 = váhy, $2 = tag
    export YOLO26_SEG_WEIGHTS="$1"
    python -u tools/eval_cv.py --methods yolo26_seg --folds 5 --device auto \
        --dataset-root "$SRC" --out-root "$PROJECT_DIR/results/eval_$2"
}

if [ "$K" -eq 5 ]; then
    echo "=== nasadený p4_mix_s0 tým istým kódom a filtrami ==="
    evaluate "$PROJECT_DIR/weights/p4_mix_s0_best.pt" "p24_shipped_p4mix0"
    exit 0
fi

[ -f "$FOLDS" ] || { echo "CHYBA: chýba $FOLDS"; exit 1; }
mapfile -t EXCLUDE < <(python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1], encoding='utf-8'))['folds'][int(sys.argv[2])]['folders']))" "$FOLDS" "$K")
echo "=== fold $K | vynechané scény (${#EXCLUDE[@]}): ${EXCLUDE[*]} | $(hostname) ==="

CV="$PROJECT_DIR/datasets/cv"
OURS="$CV/fold${K}_tiles$SFX"
MIX="$CV/fold${K}_mix$SFX"
NAME="p24_cv_fold${K}_mix_s${SEED}"
rm -rf "$OURS" "$MIX"

# Rovnaké parametre ako tiles_v1_neg (jobs/p1_tiles.sh), len bez scén foldu.
python -u tools/build_custom_yolo_dataset.py --tiles \
    --src-root "$SRC" --out-root "$OURS" \
    --train 0.8 --val 0.2 --empty-ratio 0.15 --after-negatives 300 \
    --exclude-dirs bonus "${EXCLUDE[@]}"

# Kontrola úniku: žiadna dlaždica nesmie pochádzať zo scény foldu.
python - "$OURS" "${EXCLUDE[@]}" <<'PY'
import sys
from pathlib import Path
root, excluded = Path(sys.argv[1]), sys.argv[2:]
names = [p.name for p in (root / "images").rglob("*.jpg")]
leaks = [n for n in names if any(n.startswith(f"{e}__") for e in excluded)]
print(f"dlaždíc: {len(names)}, zo scén foldu: {len(leaks)}")
sys.exit(1 if leaks else 0)
PY

for sp in train val; do mkdir -p "$MIX/images/$sp" "$MIX/labels/$sp"; done
cp "$OURS"/images/train/* "$MIX/images/train/"
cp "$OURS"/labels/train/* "$MIX/labels/train/" 2>/dev/null || true
cp "$EXT"/images/train/* "$MIX/images/train/"
cp "$EXT"/labels/train/* "$MIX/labels/train/" 2>/dev/null || true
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
    --epochs 80 --batch 16 --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0 \
    --optimizer SGD --lr0 0.01 --seed "$SEED"

BEST="$RUNS/$NAME/weights/best.pt"
[ -f "$BEST" ] || { echo "CHYBA: tréning nevytvoril $BEST"; exit 1; }
cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "najlepší mAP50(M)=%.4f v epoche %s\n", m, e}' "$RUNS/$NAME/results.csv"

evaluate "$PROJECT_DIR/weights/${NAME}_best.pt" "$NAME"
