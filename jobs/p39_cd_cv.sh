#!/bin/bash
# P39: krížová validácia po scénach aj pre ChangeFormer a Siamese U-Net.
#
# Prečo: v P9 (eval_cv, 55 párov) mali ChangeFormer 0.2196 a Siamese U-Net 0.0288, ale ich
# dotrénovanie (P7) videlo páry z väčšiny scén — ich čísla sú teda namerané prevažne na
# trénovacích scénach, kým detektor má už aj CV číslo (p16: 0.611). Tu sa oba učia na tých
# istých 5 foldoch ako detektor (results/cv/folds.json) bez scén foldu a vyhodnocujú sa
# rovnakým eval_cv; poskladá sa tools/eval_scene_cv.py s --run-pattern eval_p39_{method}_fold{k}_s0.
#
# Konfigurácie podľa najlepších z P9: ChangeFormer = cf_big (640, batch 8, 60 ep.),
# Siamese U-Net = su_base (448, batch 2, 24 ep.; su_big dal 0.0).
#
#   sbatch --array=0-9%4 ~/dp/jobs/p39_cd_cv.sh       # 0-4 changeformer, 5-9 siamese

#SBATCH --job-name=p39_cdcv
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"

I=$SLURM_ARRAY_TASK_ID
K=$(( I % 5 ))
SEED=0
SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
FOLDS="$HOME/dp/projekt/results/cv/folds.json"
CD_PAIRS="$PROJECT_DIR/datasets/cd_pairs"
OUT="$PROJECT_DIR/results/runs_cd"
WORK="$PROJECT_DIR/datasets/cv/p39_fold${K}_$I"
if [ "$I" -lt 5 ]; then
    METHOD=changeformer; EVAL_METHOD=changeformer; ENVVAR=CHANGEFORMER_WEIGHTS
    ARGS="--image-size 640 --batch-size 8 --epochs 60"
else
    METHOD=siamese; EVAL_METHOD=siamese_unet; ENVVAR=SIAMESE_UNET_WEIGHTS
    ARGS="--image-size 448 --batch-size 2 --epochs 24"
fi
NAME="p39_${METHOD}_fold${K}_s${SEED}"
[ -f "$FOLDS" ] || { echo "CHYBA: chýba $FOLDS"; exit 1; }
mapfile -t EXCLUDE < <(python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1], encoding='utf-8'))['folds'][int(sys.argv[2])]['folders']))" "$FOLDS" "$K")
echo "=== P39 $METHOD | fold $K | vynechané scény: ${EXCLUDE[*]} | $(hostname) ==="

rm -rf "$WORK"; mkdir -p "$WORK" "$OUT"
# Tréningové dáta bez scén foldu. ChangeFormer číta priečinky scén priamo (symlinky),
# Siamese číta index.csv s cestami — filtruje sa podľa stĺpca source_image_id (= scéna);
# riadky "test" sa pridajú k tréningu, validácia ostáva z tréningových scén.
python - "$SRC" "$CD_PAIRS/index.csv" "$WORK" "$METHOD" "${EXCLUDE[@]}" <<'PY'
import csv, os, sys
from pathlib import Path
src, index, work, method, excluded = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], set(sys.argv[5:])
if method == "changeformer":
    root = work / "scenes"; root.mkdir()
    kept = [d for d in sorted(src.iterdir()) if d.is_dir() and d.name not in excluded]
    for d in kept:
        os.symlink(d, root / d.name)
    missing = excluded - {d.name for d in src.iterdir() if d.is_dir()}
    print(f"scén v tréningu: {len(kept)}, vynechané: {len(excluded)}, nenájdené: {sorted(missing)}")
    sys.exit(1 if missing else 0)
rows = list(csv.DictReader(index.open(encoding="utf-8", newline="")))
out = [dict(r, split="train" if r["split"] == "test" else r["split"]) for r in rows if r["source_image_id"] not in excluded]
leak = {r["source_image_id"] for r in out} & excluded
with (work / "index.csv").open("w", encoding="utf-8", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(out)
print(f"párov: {len(rows)} -> {len(out)} (train {sum(r['split']=='train' for r in out)}, val {sum(r['split']=='val' for r in out)}), únik scén: {sorted(leak)}")
sys.exit(1 if leak or not any(r["split"] == "val" for r in out) else 0)
PY

if [ "$METHOD" = "changeformer" ]; then
    python -u launcher/train_changeformer_cd.py --dataset-root "$WORK/scenes" \
        --output-root "$OUT" --run-name "$NAME" --seed "$SEED" $ARGS \
        --canonical-weights-out "$WORK/canonical.pt" 2>&1 | tail -40
else
    python -u launcher/train_siamese_unet_cd.py --index-csv "$WORK/index.csv" \
        --output-root "$OUT" --run-name "$NAME" --seed "$SEED" $ARGS \
        --canonical-weights-out "$WORK/canonical.pt" 2>&1 | tail -40
fi

RUN_DIR="$(find "$OUT" -maxdepth 1 -type d -name "*__${NAME}__*" | sort | tail -1)"
[ -n "$RUN_DIR" ] && [ -f "$RUN_DIR/best.pt" ] || { echo "CHYBA: chýba best.pt pre $NAME"; exit 1; }
cp "$RUN_DIR/best.pt" "$PROJECT_DIR/weights/${NAME}_best.pt"
rm -rf "$WORK"

export "$ENVVAR=$PROJECT_DIR/weights/${NAME}_best.pt"
python -u tools/eval_cv.py --methods "$EVAL_METHOD" --folds 5 --device auto \
    --dataset-root "$SRC" --out-root "$PROJECT_DIR/results/eval_$NAME"
