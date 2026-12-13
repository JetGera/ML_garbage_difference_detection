#!/bin/bash
# P10a: príprava dát pre experiment so syntetikou — banka, scény, dlaždicové sady.
#
# Prečo samostatnou úlohou, a nie vnútri trénovania. V poli `--array=0-15%4` štyri
# súbežné úlohy sú ten istý variant s rôznymi sidmi, a všetky štyri by sa
# pustili budovať jeden adresár datasetu. Presne táto trieda chyby (dva procesy,
# jeden súbor) 21. septembra pokazila cache signálov pri hybrid_check. Príprava preto
# ide jedna, pred trénovaním, a trénovanie len číta hotové.
#
# CPU úloha: rezanie a syntéza nevyžadujú GPU.
#
#   sbatch ~/dp/jobs/p10a_prep.sh

#SBATCH --job-name=p10a_prep
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --account=perun26011508
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
BANK="$PROJECT_DIR/datasets/synthetic/bank"
TOOLS="$HOME/dp/projekt/tools"
COUNTS=(0 100 200 400)

echo "=== 1/3 banka inštancií ==="
if [ -f "$BANK/instances.json" ]; then
    echo "už existuje: $(python -c "import json;print(len(json.load(open('$BANK/instances.json'))))" ) inštancií"
else
    python -u "$TOOLS/build_synthetic_scenes.py" extract --src-root "$SRC" --out "$BANK"
fi

echo
echo "=== 2/3 syntetické scény ==="
for COUNT in "${COUNTS[@]}"; do
    [ "$COUNT" -eq 0 ] && continue
    SCENES="$PROJECT_DIR/datasets/synthetic/scenes_${COUNT}"
    if [ -d "$SCENES" ]; then
        echo "$COUNT: už existuje ($(ls "$SCENES" | grep -c '^synth__' || echo 0) scén)"
        continue
    fi
    echo "--- generovanie $COUNT scén ---"
    python -u "$TOOLS/build_synthetic_scenes.py" compose \
        --bank "$BANK" --out "$SCENES" --src-root "$SRC" --count "$COUNT" --seed 0
    python -u "$TOOLS/build_synthetic_scenes.py" sheet \
        --scenes "$SCENES" --out "$SCENES/_contact_sheet.jpg" --limit 36 --raw
done

echo
echo "=== 3/3 dlaždicové sady ==="
for COUNT in "${COUNTS[@]}"; do
    DS="$PROJECT_DIR/datasets/tiles_synth${COUNT}"
    if [ -f "$DS/data.yaml" ]; then
        echo "$COUNT: už existuje"
        continue
    fi
    EXTRA=()
    [ "$COUNT" -gt 0 ] && EXTRA=(--extra-src-root "$PROJECT_DIR/datasets/synthetic/scenes_${COUNT}")
    echo "--- zostavenie tiles_synth${COUNT} ---"
    python -u "$TOOLS/build_custom_yolo_dataset.py" --tiles \
        --src-root "$SRC" --out-root "$DS" \
        --train 0.8 --val 0.2 --empty-ratio 0.15 --after-negatives 300 \
        "${EXTRA[@]}"
done

echo
echo "=== súhrn ==="
printf '%-10s %8s %8s %10s %9s\n' 'variant' 'train' 'val' 'synt.train' 'synt.val'
FAIL=0
for COUNT in "${COUNTS[@]}"; do
    DS="$PROJECT_DIR/datasets/tiles_synth${COUNT}"
    TR=$(ls "$DS/images/train" 2>/dev/null | wc -l)
    VA=$(ls "$DS/images/val" 2>/dev/null | wc -l)
    ST=$(ls "$DS/images/train" 2>/dev/null | grep -c '^synth__' || true)
    SV=$(ls "$DS/images/val" 2>/dev/null | grep -c '^synth__' || true)
    printf '%-10s %8s %8s %10s %9s\n' "$COUNT" "$TR" "$VA" "$ST" "$SV"
    # Validácia musí zostať čisto reálna, inak metrika meria samu seba.
    [ "$SV" -ne 0 ] && { echo "CHYBA: únik syntetiky do val pri variante $COUNT"; FAIL=1; }
done
[ "$FAIL" -eq 0 ] || exit 1
echo
echo "príprava dokončená, možno zadať p10_synthetic.sh"
