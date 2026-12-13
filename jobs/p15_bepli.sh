#!/bin/bash
# P15, krok 1: sťahovanie a konverzia BePLi v2 — najväčšia zostávajúca sada.
#
# 3722 obrázkov a 118 572 masiek oproti 3813 objektom u DWSD, teda 31-krát
# viac označených objektov. Doména — pláž: podklad namiesto asfaltu, ale geometria
# snímania (z ruky, zhora nadol na zem) a morfológia objektov sú rovnaké.
#
# ⚠️ LICENCIA CC BY-NC-SA 4.0 — nekomerčná s dedením, na rozdiel od
# DWSD (CC BY 4.0). Váhy trénované s týmito dátami dedia nárok na
# nekomerčné použitie. Pre diplomovú prácu je to prípustné pri uvedení
# zdroja; pre komerčné nasadenie aplikácie — nie. Preto trénovanie
# na BePLi prebieha OSOBITNOU vetvou a nemieša sa do hlavných váh, kým
# nie je prijaté rozhodnutie o komerčnom použití.
#
# Zdroj: SEANOE, DOI 10.17882/96963
#
# CPU úloha: sťahovať a konvertovať na GPU uzle nemá zmysel.
#
#   sbatch ~/dp/jobs/p15_bepli.sh
#   sbatch ~/dp/jobs/p15_bepli.sh 200      # rýchla kontrola konvertora

#SBATCH --job-name=p15_bepli
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --account=perun26011508
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

MAX_IMAGES="${1:-}"
URL="https://www.seanoe.org/data/00858/96963/data/106157.tar.gz"
RAW="$PROJECT_DIR/datasets/external/BePLi"
OUT="$PROJECT_DIR/datasets/external/bepli_yolo"
ARCHIVE="$RAW/106157.tar.gz"

mkdir -p "$RAW"
df -h "$PROJECT_DIR" | tail -1

if [ ! -f "$ARCHIVE" ]; then
    echo "=== sťahovanie (~8 GB) ==="
    # -C - pokračuje v prerušenom sťahovaní: 8 GB na jeden pokus nemusí prejsť.
    curl -L -C - --retry 5 --retry-delay 10 -o "$ARCHIVE" "$URL"
else
    echo "archív už existuje: $(du -h "$ARCHIVE" | cut -f1)"
fi
ls -la "$ARCHIVE"

if [ ! -d "$RAW/extracted" ]; then
    echo "=== rozbalenie ==="
    mkdir -p "$RAW/extracted"
    tar -xzf "$ARCHIVE" -C "$RAW/extracted"
fi
echo "rozbalené, najvyššia úroveň:"
ls "$RAW/extracted" | head -10
echo "obrázkov nájdených: $(find "$RAW/extracted" -type f \( -name '*.png' -o -name '*.jpg' \) | wc -l)"
echo "JSON nájdených:"
find "$RAW/extracted" -name '*.json' -printf '  %s %p\n' 2>/dev/null | sort -rn | head -5

# BePLi ukladá VŠETKY 118 572 anotácie v RLE, a nie polygónmi — bez dekodéra
# konvertor dáva nula objektov. pycocotools treba len tu.
python -c "import pycocotools" 2>/dev/null || pip install --quiet pycocotools
python -c "from pycocotools import mask; print('pycocotools pripravený')"

echo
echo "=== konverzia do YOLO-seg (všetkých 13 tried sa zlučuje do jednej) ==="
ARGS=""
[ -n "$MAX_IMAGES" ] && ARGS="--max-images $MAX_IMAGES"
python -u "$HOME/dp/projekt/tools/convert_external_dataset.py" \
    --source coco --root "$RAW/extracted" --out "$OUT" \
    --val-ratio 0.1 --seed 0 --min-area 16 $ARGS

echo
echo "=== SÚHRN ==="
for sp in train val; do
    echo "  $sp: $(ls "$OUT/images/$sp" 2>/dev/null | wc -l) obrázkov"
done
du -sh "$OUT" 2>/dev/null
cat "$OUT/data.yaml" 2>/dev/null
