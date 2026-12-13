#!/bin/bash
# P12, krok 1: prebudovanie dlaždíc opraveným rezačom.
#
# Predchádzajúci rezač spracúval len zátvorkový tvar mien ('before (1).jpg'), ktorý
# v sade nie je — skutočné mená sú 'before 1.JPG'. Kvôli tomu sa v priečinkoch 43, 44, 45
# stratil druhý označený pár a trénovanie išlo na 52 scénach z 55. Vyhodnotenie trpelo
# tým istým (opravené 17.09.2026), preto sa sady uvádzajú do súladu.
#
#   sbatch ~/dp/jobs/p12_tiles.sh

#SBATCH --job-name=p12_tiles
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --account=perun26011508
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:40:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
BUILDER="$HOME/dp/projekt/tools/build_custom_yolo_dataset.py"
OUT="$PROJECT_DIR/datasets/tiles_v2_neg"

echo "Node: $(hostname) | zdroj: $SRC"
python - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "/mnt/home/mastke283/dp/projekt")
sys.path.insert(0, "/mnt/home/mastke283/dp/projekt/metrics")
from extract_method_metrics import discover_pairs
pairs, skipped = discover_pairs(Path("/mnt/project/perun26011508/datasets/Dataset/!masks_for_training"))
print("párov v zdroji: %d (preskočených adresárov: %d)" % (len(pairs), len(skipped)))
assert len(pairs) == 55, "rezať má zmysel len na opravenom kóde (očakávalo sa 55 párov)"
PY

# Nastavenia sú tie isté ako pri tiles_v1_neg: porovnanie má zmysel len pri jedinom rozdiele —
# zložení scén. Meniť zároveň prekrytie alebo podiel negatívov nemožno, inak sa efekt
# troch pridaných scén nedá oddeliť od efektu zmeny nastavení.
python "$BUILDER" --tiles \
    --src-root "$SRC" --out-root "$OUT" \
    --train 0.8 --val 0.2 --empty-ratio 0.15 --after-negatives 300

echo
echo "=== POROVNANIE S PREDCHÁDZAJÚCOU SADOU ==="
for d in tiles_v1_neg tiles_v2_neg; do
    p="$PROJECT_DIR/datasets/$d"
    tr=$(ls "$p/images/train" 2>/dev/null | wc -l)
    va=$(ls "$p/images/val" 2>/dev/null | wc -l)
    lb=$(cat "$p"/labels/train/*.txt 2>/dev/null | wc -l)
    echo "$d: train $tr, val $va, objektov v train $lb"
done
