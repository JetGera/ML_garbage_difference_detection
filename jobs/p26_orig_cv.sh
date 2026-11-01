#!/bin/bash
# P26: krížová validácia po scénach pre RECEPT PÔVODNÉHO MODELU `yolo26m_seg_custom`.
#
# Prečo: prírastok nasadeného modelu nad pôvodným sa doteraz meral na scénach, ktoré
# oba modely videli pri učení. Pôvodný model sa pritom učil na INOM rozdelení scén než
# dlaždicové modely (`datasets/custom/masks_for_training_yolo`, 27.06.2026: train 40
# snímok, val 10/18/43, test 11/21/23/26/27/28/31/41) — 8 z 10 validačných scén
# nasadeného modelu (3, 5, 34, 39, 40, 44, 46, 49) mal v tréningu. Porovnanie „na
# scénach, ktoré nevidel ani jeden" preto nemá čo porovnávať. Férové číslo dá len to,
# že sa aj pôvodný recept naučí po foldoch z P24 a ohodnotí na scénach foldu.
#
# Recept = train_args uložené v checkpointe pôvodného modelu (yolo26m z TACO checkpointu,
# celé snímky bez dlaždíc a bez negatívov, 200 epôch, patience 50, batch 1, imgsz 1280,
# optimizer auto, predvolené augmentácie). Dáta sa zostavia tým istým nástrojom v režime
# celých snímok (split 0.8 / 0.1 / 0.1) bez scén foldu.
#
# Každý model foldu sa ohodnotí dvakrát: so svojimi (starými) filtrami, ako pôvodný model
# v zmrazenej tabuľke, a s nasadenými. Úloha 5 prehodnotí samotný pôvodný model tým istým
# kódom pre párové porovnanie.
#
#   sbatch --array=0-5%3 ~/dp/jobs/p26_orig_cv.sh          # sid 0
#   sbatch --array=3 ~/dp/jobs/p26_orig_cv.sh 1            # opakovanie zrúteného foldu

#SBATCH --job-name=p26_ocv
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
SEED="${1:-0}"
SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
FOLDS="$HOME/dp/projekt/results/cv/folds.json"
RUNS="$PROJECT_DIR/results/runs"
ORIG="$PROJECT_DIR/weights/yolo26m_seg_custom_best.pt"
BASE="$PROJECT_DIR/weights/yolo26m_seg_taco_best.pt"

evaluate() {  # $1 = váhy, $2 = tag; ohodnotí so starými aj nasadenými filtrami
    export YOLO26_SEG_WEIGHTS="$1"
    for mode in old new; do
        if [ "$mode" = old ]; then export YOLO26_HUGE_FILTER=1 YOLO26_LARGE_BLOB_FILTERS=1
        else export YOLO26_HUGE_FILTER=0 YOLO26_LARGE_BLOB_FILTERS=0; fi
        python -u tools/eval_cv.py --methods yolo26_seg --folds 5 --device auto \
            --dataset-root "$SRC" --out-root "$PROJECT_DIR/results/eval_$2_$mode"
    done
}

if [ "$K" -eq 5 ]; then
    echo "=== pôvodný yolo26m_seg_custom tým istým kódom ==="
    evaluate "$ORIG" "p26_orig"
    exit 0
fi

[ -f "$FOLDS" ] || { echo "CHYBA: chýba $FOLDS"; exit 1; }
mapfile -t EXCLUDE < <(python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1], encoding='utf-8'))['folds'][int(sys.argv[2])]['folders']))" "$FOLDS" "$K")
echo "=== fold $K | sid $SEED | vynechané scény (${#EXCLUDE[@]}): ${EXCLUDE[*]} | $(hostname) ==="

NAME="p26_origcv_fold${K}_s${SEED}"
DATA="$PROJECT_DIR/datasets/cv/orig_fold${K}_s${SEED}"
rm -rf "$DATA"

python -u tools/build_custom_yolo_dataset.py \
    --src-root "$SRC" --out-root "$DATA" --train 0.8 --val 0.1 \
    --exclude-dirs bonus "${EXCLUDE[@]}"

# Kontrola úniku: žiadna snímka nesmie pochádzať zo scény foldu.
python - "$DATA" "${EXCLUDE[@]}" <<'PY'
import sys
from pathlib import Path
root, excluded = Path(sys.argv[1]), sys.argv[2:]
names = [p.name for p in (root / "images").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
leaks = [n for n in names if any(n.startswith(f"{e}__") for e in excluded)]
split = {s: len(list((root / "images" / s).glob("*"))) for s in ("train", "val", "test")}
print(f"snímok: {len(names)} {split}, zo scén foldu: {len(leaks)}")
sys.exit(1 if leaks or not split["train"] or not split["val"] else 0)
PY

# Recept z checkpointu: všetky train_args pôvodného behu, ktoré súčasná verzia Ultralytics
# pozná, okrem ciest a prostredia. Sid sa prepíše, zvyšok zostáva.
python - "$ORIG" "$BASE" "$DATA/data.yaml" "$RUNS" "$NAME" "$SEED" "$SLURM_CPUS_PER_TASK" <<'PY'
import sys
import torch
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

orig, base, data, project, name, seed, workers = sys.argv[1:8]
args = torch.load(orig, map_location="cpu", weights_only=False)["train_args"]
skip = {"model", "data", "project", "name", "device", "workers", "save_dir", "resume",
        "exist_ok", "seed", "mode", "task", "cache"}
recipe = {k: v for k, v in args.items() if k in DEFAULT_CFG_DICT and k not in skip}
dropped = sorted(k for k in args if k not in DEFAULT_CFG_DICT)
print("recept:", {k: recipe[k] for k in ("epochs", "patience", "batch", "imgsz", "optimizer",
                                          "lr0", "mosaic", "copy_paste", "scale", "close_mosaic")})
print("vynechané (nepozná ich súčasná verzia):", dropped)
YOLO(base).train(data=data, project=project, name=name, exist_ok=True, device=0,
                 workers=int(workers), seed=int(seed), **recipe)
PY

BEST="$RUNS/$NAME/weights/best.pt"
[ -f "$BEST" ] || { echo "CHYBA: tréning nevytvoril $BEST"; exit 1; }
cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
awk -F, 'NR==1 {for (i = 1; i <= NF; i++) if ($i ~ /mAP50\(M\)/) c = i}
         NR>1 {n = $1; if ($c + 0 > m) {m = $c + 0; e = $1}}
         END {printf "najlepší mAP50(M)=%.4f v epoche %s z %s\n", m, e, n}' "$RUNS/$NAME/results.csv"

evaluate "$PROJECT_DIR/weights/${NAME}_best.pt" "$NAME"
