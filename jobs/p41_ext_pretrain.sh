#!/bin/bash
# P41: ako použiť externé dáta bez toho, aby zriedili naše scény (pokračovanie P38).
#
# P38: pridanie Wade / pLitter / CLICK k receptu p16_full vždy zhoršilo krížovú validáciu
# (0.611 → 0.590 / 0.536 / 0.500). Naše dlaždice sú v p16 mixe len ~11 % (≈500 z ≈4400),
# každá ďalšia sada ich podiel ešte zníži. Dve cesty, ako to obísť:
#
#   stage1      predtréning na VŠETKÝCH externých sadách (DWSD, BePLi, Wade, pLitter, CLICK),
#               bez jedinej našej snímky → nezávisí od foldu, trénuje sa raz. Štart yolo26l-seg (COCO).
#               Val = 300 náhodných externých snímok (sid 0), vyňatých z tréningu.
#   ft_ours K   2. etapa: z váh stage1 len na naše dlaždice foldu K (bez scén foldu).
#   ft_mix K    2. etapa: z váh stage1 na recept p16_full foldu K (naše + DWSD + BePLi) —
#               rovnaké ako p16 v P27/P33, mení sa len inicializácia.
#   cap K       jedna etapa, p16_full + Wade/pLitter/CLICK obmedzené na 15 % tréningu
#               (po tretine z každej sady, náhodný výber sid 0) — namiesto celých sád ako v P38.
#
# Porovnanie: p16_full v krížovej validácii (P33) IoU 0.611, rovnaký kód a filtre.
#
#   S1=$(sbatch --parsable p41_ext_pretrain.sh stage1)
#   sbatch --dependency=afterok:$S1 --array=0-4 p41_ext_pretrain.sh ft_ours
#   sbatch --dependency=afterok:$S1 --array=0-4 p41_ext_pretrain.sh ft_mix
#   sbatch --array=0-4 p41_ext_pretrain.sh cap

#SBATCH --job-name=p41_ext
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

MODE="${1:?mode: stage1|ft_ours|ft_mix|cap}"
SEED="${2:-0}"
K="${SLURM_ARRAY_TASK_ID:-0}"
# P52: P41_FP32=1 → tréning bez AMP (P51: odstraňuje haváriu NaN), meno s príponou _fp32
FP=""; EXTRA=()
if [ "${P41_FP32:-0}" = 1 ]; then FP="_fp32"; EXTRA=(--no-amp); fi
SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
FOLDS="$HOME/dp/projekt/results/cv/folds.json"
EXT="$PROJECT_DIR/datasets/external"
CV="$PROJECT_DIR/datasets/cv"
RUNS="$PROJECT_DIR/results/runs"
BASE="$PROJECT_DIR/weights/yolo26l-seg.pt"
STAGE1="$PROJECT_DIR/weights/p41_stage1_ext_s0_best.pt"
NEW_EXT=("$EXT/wade_yolo" "$EXT/plitter_yolo" "$EXT/click_yolo")
export YOLO26_HUGE_FILTER=0
export YOLO26_LARGE_BLOB_FILTERS=0

for X in "$EXT/dwsd_yolo" "$EXT/bepli_yolo" "${NEW_EXT[@]}"; do
    [ -d "$X/images/train" ] || { echo "CHYBA: chýba $X"; exit 1; }
done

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
        --optimizer SGD --lr0 "$5" --seed "$SEED" "${EXTRA[@]}"
    BEST="$RUNS/$2/weights/best.pt"
    [ -f "$BEST" ] || { echo "CHYBA: tréning nevytvoril $BEST"; exit 1; }
    awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "najlepší mAP50(M)=%.4f v epoche %s\n", m, e}' "$RUNS/$2/results.csv"
}
evaluate() {  # $1 meno
    export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/${1}_best.pt"
    python -u tools/eval_cv.py --methods yolo26_seg --folds 5 --device auto \
        --dataset-root "$SRC" --out-root "$PROJECT_DIR/results/eval_$1"
}

echo "=== P41 $MODE$FP | fold $K | sid $SEED | $(hostname) ==="
case "$MODE" in
  stage1)
    NAME="p41_stage1_ext_s${SEED}"
    MIX="$PROJECT_DIR/datasets/p41_stage1_mix"
    rm -rf "$MIX"; for sp in train val; do mkdir -p "$MIX/images/$sp" "$MIX/labels/$sp"; done
    for X in "$EXT/dwsd_yolo" "$EXT/bepli_yolo" "${NEW_EXT[@]}"; do add_set "$X" "$MIX"; done
    python - "$MIX" <<'PY'
import random, sys
from pathlib import Path
root = Path(sys.argv[1])
imgs = sorted((root / "images/train").iterdir())
random.Random(0).shuffle(imgs)
for im in imgs[:300]:
    im.rename(root / "images/val" / im.name)
    lab = root / "labels/train" / (im.stem + ".txt")
    if lab.exists():
        lab.rename(root / "labels/val" / lab.name)
PY
    write_yaml "$MIX"
    train "$MIX/data.yaml" "$NAME" "$BASE" 40 0.01
    cp "$RUNS/$NAME/weights/best.pt" "$STAGE1"
    rm -rf "$MIX"
    echo "stage1 hotová: $STAGE1"
    exit 0
    ;;
  ft_ours|ft_mix|cap)
    fold_checks
    NAME="p41_cv_fold${K}_${MODE}${FP}_s${SEED}"
    MIX="$CV/fold${K}_p41_${MODE}${FP}_s${SEED}"
    rm -rf "$MIX"; for sp in train val; do mkdir -p "$MIX/images/$sp" "$MIX/labels/$sp"; done
    add_set "$OURS" "$MIX"
    cp "$OURS"/images/val/* "$MIX/images/val/"
    cp "$OURS"/labels/val/* "$MIX/labels/val/" 2>/dev/null || true
    if [ "$MODE" != ft_ours ]; then
        add_set "$EXT/dwsd_yolo" "$MIX"; add_set "$EXT/bepli_yolo" "$MIX"
    fi
    if [ "$MODE" = cap ]; then
        # 15 % tréningu z nových sád, po tretine z každej
        python - "$MIX" "${NEW_EXT[@]}" <<'PY'
import random, shutil, sys
from pathlib import Path
mix, sets = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
n_base = len(list((mix / "images/train").iterdir()))
n_new = round(0.15 / 0.85 * n_base)
per = n_new // len(sets)
for s in sets:
    imgs = sorted((s / "images/train").iterdir())
    random.Random(0).shuffle(imgs)
    for im in imgs[:per]:
        shutil.copy2(im, mix / "images/train" / im.name)
        lab = s / "labels/train" / (im.stem + ".txt")
        if lab.exists():
            shutil.copy2(lab, mix / "labels/train" / lab.name)
    print(f"{s.name}: {min(per, len(imgs))} z {len(imgs)}")
print(f"základ {n_base}, nové {per * len(sets)} (cieľ 15 %)")
PY
    fi
    write_yaml "$MIX"
    if [ "$MODE" = cap ]; then
        START="$BASE"; EPOCHS=60; LR=0.01
    else
        [ -f "$STAGE1" ] || { echo "CHYBA: chýba $STAGE1 (najprv stage1)"; exit 1; }
        START="$STAGE1"; EPOCHS=60; LR=0.005
    fi
    train "$MIX/data.yaml" "$NAME" "$START" "$EPOCHS" "$LR"
    cp "$RUNS/$NAME/weights/best.pt" "$PROJECT_DIR/weights/${NAME}_best.pt"
    rm -rf "$MIX"
    evaluate "$NAME"
    ;;
  *) echo "CHYBA: neznámy režim $MODE"; exit 1 ;;
esac
