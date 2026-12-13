#!/bin/bash
# Kontrola HYBRIDU s novými váhami detektora.
#
# Prečo osobitne od eval_cv: hybrid sa neopiera o IoU masky, ale o ÚBYTOK PLOCHY
# medzi "pred" a "po" (váha 0.3), signál znečistenia z EfficientNet (0.5)
# a rozdiel CLIP (0.2). Zlepšenie IoU detektora nezaručuje zlepšenie úbytku
# plochy: ak model nájde viac na "pred" aj na "po", delta sa nezmení.
# Navyše váhy fúzie boli vyladené grid-search pre PREDCHÁDZAJÚCI model.
#
#   sbatch ~/dp/jobs/hybrid_check.sh <váhy.pt> <tag>
# Napríklad: sbatch ~/dp/jobs/hybrid_check.sh p1b_mixed_best.pt mixed

#SBATCH --job-name=hybrid_check
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base

WEIGHTS_NAME="${1:-p1_tiles_neg_best.pt}"
TAG="${2:-tilesneg}"
# Argumenty od tretieho sú priradenia v tvare NÁZOV=hodnota, exportujú sa
# do prostredia. Takto sa overuje variant postprocesingu bez osobitného skriptu:
#   sbatch hybrid_check.sh p4_mix_s0_best.pt nolarge YOLO26_HUGE_FILTER=0 YOLO26_LARGE_BLOB_FILTERS=0
# Cez sbatch --export sa to odovzdať nedá: na PERUN naň odpovedá
# "user env retrieval failed requeued held".
for kv in "${@:3}"; do
    case "$kv" in
        *=*) export "$kv"; echo "prepísanie: $kv" ;;
        *) echo "preskakujem argument bez '=': $kv" ;;
    esac
done
export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/$WEIGHTS_NAME"
export EFFICIENTNET_CLS_WEIGHTS="$PROJECT_DIR/weights/efficientnet_best.pt"

echo "==========================================================="
echo " Job:   ${SLURM_JOB_ID:-mimo SLURM} na $(hostname)"
echo " YOLO:  $YOLO26_SEG_WEIGHTS"
echo " EffNet: $EFFICIENTNET_CLS_WEIGHTS"
echo " Tag:   $TAG"
echo "==========================================================="
[ -f "$YOLO26_SEG_WEIGHTS" ] || { echo "CHYBA: chýba $YOLO26_SEG_WEIGHTS"; exit 1; }
[ -f "$EFFICIENTNET_CLS_WEIGHTS" ] || { echo "CHYBA: chýbajú váhy EfficientNet"; exit 1; }

cd "$HOME/dp/projekt"

# Cache signálov je jedinečná pre tag PODĽA CESTY, a nie premiestnením súboru.
#
# Predchádzajúca schéma (mv starej cache na začiatku, cp výslednej na konci) držala len
# na tom, že úlohy bežia po jednej. 21. septembra 2026 sa dve úlohy (87240 a 87241)
# ocitli na gpu01 naraz, obe zapisovali do spoločného signals.json po každom
# páre a prepisovali sa navzájom; druhá navyše odniesla pracovný súbor prvej príkazom
# mv. Výsledok: v kópii jednej z nich je 182 záznamov namiesto 187 a čísla oboch sú pomiešané.
# Teraz cestu určuje premenná a paralelné behy sa fyzicky nepretínajú.
CACHE_DIR="$PROJECT_DIR/results/signals_cache"
mkdir -p "$CACHE_DIR"
export HYBRID_SIGNALS_CACHE="$CACHE_DIR/signals_$TAG.json"
echo "cache signálov: $HYBRID_SIGNALS_CACHE"

echo
echo "=== 1/3 extrakcia signálov (najdlhšia časť) ==="
START=$(date +%s)
python -u tools/eval_hybrid.py extract
echo "extrakcia trvala $(( ($(date +%s)-START)/60 )) min"

echo
echo "=== 2/3 aktuálne váhy fúzie: vyvážená presnosť ==="
python -u tools/ablation.py 2>&1 | tail -30

echo
echo "=== 3/3 prehľadávanie váh fúzie pre nový model ==="
python -u tools/eval_hybrid.py search 2>&1 | tail -25

echo
echo "=== cache signálov ==="
cp "$HYBRID_SIGNALS_CACHE" "$PROJECT_DIR/results/signals_$TAG.json" 2>/dev/null
ls -lh "$PROJECT_DIR/results/signals_$TAG.json"
# Kontrola úplnosti: neúplná cache znamená, že sa beh s niečím prekrýval.
python - <<'PY'
import json, os
from pathlib import Path
path = Path(os.environ["HYBRID_SIGNALS_CACHE"])
records = json.loads(path.read_text(encoding="utf-8"))
ok = [r for r in records if r.get("signals") and not r.get("error")]
pos = sum(1 for r in ok if r["label"] == 1)
print(f"záznamov v cache: {len(ok)} (+{pos} / -{len(ok) - pos})")
PY
