#!/bin/bash
# P16: trénovanie s BePLi — najväčšia dostupná externá sada.
#
# Pomer dát: naše 596 dlaždíc, DWSD 700 obrázkov / 3813 objektov,
# BePLi 3722 obrázkov / ~123 000 objektov. BePLi je 32-krát väčší ako DWSD
# podľa objektov, ale doména je ďalej (pláž, podklad) a hustota iná — 33 objektov
# na snímku oproti jednotkám u nás.
#
# ⚠️ LICENCIA BePLi — CC BY-NC-SA 4.0 (nekomerčná, s dedením).
# Váhy z tejto vetvy sú vhodné na prácu a výskum, ale NIE na komerčné
# nasadenie. Preto je vetva osobitná: ak výsledok obmedzenie nevykompenzuje,
# do dodávky idú váhy bez BePLi.
#
# Dva varianty, aby sa oddelil efekt objemu od efektu domény:
#   full  — celý BePLi
#   quart — štvrtina BePLi (objemom porovnateľné s niekoľkými DWSD)
#
#   sbatch --array=0-3%2 ~/dp/jobs/p16_bepli_train.sh full
#   sbatch --array=0-3%2 ~/dp/jobs/p16_bepli_train.sh quart

#SBATCH --job-name=p16_bepli
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

# Variant sa zadáva argumentom, sid — indexom poľa. Predchádzajúca schéma zabalila
# oba do indexu (I/2 a I%2) a neumožňovala spustiť viac ako dva sidy na variant,
# a dva sidy v tomto projekte trikrát dali nesprávnu odpoveď.
#   sbatch --array=0-3%2 p16_bepli_train.sh full
V="${1:-full}"
case "$V" in full|quart) ;; *) echo "variant musí byť full alebo quart"; exit 1 ;; esac
SEED="${SLURM_ARRAY_TASK_ID:-0}"
NAME="p16_${V}_s${SEED}"

OURS="$PROJECT_DIR/datasets/tiles_v2_neg"
DWSD="$PROJECT_DIR/datasets/external/dwsd_yolo"
BEPLI="$PROJECT_DIR/datasets/external/bepli_yolo"
MIX="$PROJECT_DIR/datasets/mix_v2_dwsd_bepli_$V"
RUNS="$PROJECT_DIR/results/runs"

[ -f "$BEPLI/data.yaml" ] || { echo "CHYBA: BePLi nie je skonvertovaný"; exit 1; }

# Sadu zostavuje len sid 0; ostatné čakajú na hotový data.yaml.
if [ ! -f "$MIX/data.yaml" ] && [ "$SEED" = "0" ]; then   # sadu zostavuje len sid 0
    echo "--- zostavujem sadu: naše + DWSD + BePLi ($V) ---"
    for sp in train val; do mkdir -p "$MIX/images/$sp" "$MIX/labels/$sp"; done
    for SRC in "$OURS" "$DWSD"; do
        cp "$SRC"/images/train/* "$MIX/images/train/" 2>/dev/null || true
        cp "$SRC"/labels/train/* "$MIX/labels/train/" 2>/dev/null || true
    done
    # Validačná časť — len naše dlaždice: metrika má merať našu doménu.
    cp "$OURS"/images/val/* "$MIX/images/val/" 2>/dev/null || true
    cp "$OURS"/labels/val/* "$MIX/labels/val/" 2>/dev/null || true

    # Preriedenie je deterministické (každá N-tá podľa zoradeného zoznamu),
    # aby bol variant quart reprodukovateľný a porovnateľný medzi sidmi.
    STEP=1; [ "$V" = "quart" ] && STEP=4
    n=0
    for f in $(ls "$BEPLI/images/train" | sort); do
        n=$((n+1))
        [ $(( (n-1) % STEP )) -eq 0 ] || continue
        cp "$BEPLI/images/train/$f" "$MIX/images/train/" 2>/dev/null || true
        cp "$BEPLI/labels/train/${f%.jpg}.txt" "$MIX/labels/train/" 2>/dev/null || true
    done

    python - "$MIX" <<'PY'
import sys, yaml
from pathlib import Path
root = Path(sys.argv[1])
(root / "data.yaml").write_text(yaml.safe_dump({
    "path": str(root), "train": "images/train", "val": "images/val",
    "names": {0: "trash"}}, sort_keys=False), encoding="utf-8")
print("data.yaml pripravený")
PY
    echo "train: $(ls "$MIX/images/train" | wc -l), val: $(ls "$MIX/images/val" | wc -l)"
fi

for i in $(seq 1 90); do [ -f "$MIX/data.yaml" ] && break; sleep 20; done
[ -f "$MIX/data.yaml" ] || { echo "CHYBA: sada sa nezostavila"; exit 1; }

echo "=== $NAME | sada: $MIX/data.yaml ($(ls "$MIX/images/train" | wc -l) obrázkov) ==="
python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$MIX/data.yaml" \
    --weights "$PROJECT_DIR/weights/yolo26l-seg.pt" \
    --model "$PROJECT_DIR/weights/yolo26l-seg.pt" \
    --project "$RUNS" --name "$NAME" \
    --epochs 60 --batch 16 --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0 \
    --optimizer SGD --lr0 0.01 --seed "$SEED"

BEST="$RUNS/$NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
    awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "najlepší mAP50(M)=%.4f na epoche %s\n", m, e}' \
        "$RUNS/$NAME/results.csv"
fi
