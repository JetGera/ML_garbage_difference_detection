#!/bin/bash
# P10: export váh do ONNX a TensorRT + tabuľka «backend x čas x IoU».
#
# Čo je tu dôležité vedieť o prenosnosti:
#   .pt     — prenosné všade, kde je ultralytics a torch
#   .onnx   — prenosné medzi strojmi; TOTO ide na notebook s 8 GB VRAM
#   .engine — TensorRT, zostavený PRE H200 a jej verziu TensorRT; na RTX 4060
#             sa nespustí, treba ho lokálne zostaviť znova z toho istého .onnx
#
# Preto je meranie .engine tu číslom pre kapitolu o optimalizácii («koľko dáva
# TensorRT na serverovej karte»), a nie artefaktom dodávky.
#
# Dve lekcie z prvého behu (17.09.2026), zapracované do štruktúry skriptu:
#   1. Závislosti sa inštalujú VOPRED. Ultralytics doinštaloval onnxruntime sám, uprostred
#      exportu, a potom v tom istom procese vypadla CUDA
#      ("Invalid CUDA 'device=0' requested") — export engine aj všetky merania zlyhali.
#   2. Každý formát a každé meranie je SAMOSTATNÝ proces. Vtedy zlyhanie jedného kroku
#      neodnesie ostatné a stav knižníc sa medzi krokmi neprelieva.
#
#   sbatch ~/dp/jobs/p10_export.sh
#   sbatch ~/dp/jobs/p10_export.sh p4_mix_s0_best.pt

#SBATCH --job-name=p10_export
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=05:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"
cd "$HOME/dp/projekt"

# Ultralytics hľadá distribúciu s menom "onnxruntime", nenájde ju (nainštalovaný je
# onnxruntime-gpu, modul je ten istý) a doinštaluje CPU zostavu navrch — potom sa ONNX
# počíta na procesore a meranie visí celé hodiny. Automatické doinštalovanie vypíname.
export YOLO_AUTOINSTALL=false

W="${1:-p2_c6_s1_best.pt}"
BASE="${W%.pt}"
SRC="$PROJECT_DIR/weights/$W"
EXPORT_DIR="$PROJECT_DIR/weights/export"
D="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
mkdir -p "$EXPORT_DIR"

echo "###########################################################"
echo "#  P10: export a porovnanie backendov, $W"
echo "###########################################################"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch, ultralytics; print('torch', torch.__version__, '| ultralytics', ultralytics.__version__)"

echo
echo "--- závislosti exportu (inštalujú sa raz do prostredia) ---"
# Kontrolujeme nie prítomnosť modulu, ale prítomnosť GPU-providera: balíky onnxruntime a
# onnxruntime-gpu sa inštalujú pod jedným menom a CPU zostava prekrýva GPU zostavu.
# Prvý beh z tohto dôvodu počítal ONNX na procesore a visel celé hodiny.
python - <<'PY' || pip install --quiet --force-reinstall --no-deps onnxruntime-gpu
import sys
try:
    import onnxruntime as ort
    sys.exit(0 if "CUDAExecutionProvider" in ort.get_available_providers() else 1)
except Exception:
    sys.exit(1)
PY
python - <<'PY' || pip install --quiet onnx onnxslim
import importlib.util as u, sys
sys.exit(0 if all(u.find_spec(m) for m in ("onnx", "onnxslim")) else 1)
PY
# TensorRT 11 je novší, než očakáva zafixovaná ultralytics 8.4.53: v nej sa ešte
# používa NetworkDefinitionCreationFlag.EXPLICIT_BATCH, odstránený v TRT 11.
# Preto je verzia zafixovaná na vetve 10.x.
python -c "import tensorrt as trt; assert hasattr(trt.NetworkDefinitionCreationFlag, 'EXPLICIT_BATCH')" 2>/dev/null     || pip install --quiet 'tensorrt==10.16.1.11' || true
python - <<'PY'
import importlib.util as u
for m in ("onnx", "onnxslim", "onnxruntime", "tensorrt"):
    spec = u.find_spec(m)
    ver = ""
    if spec:
        try:
            ver = " " + __import__(m).__version__
        except Exception:
            ver = " (verzia sa nedá prečítať)"
    print("  %-14s %s%s" % (m, "je" if spec else "CHÝBA", ver))
PY
# Po doinštalovaní kontrolujeme, či je CUDA v poriadku: práve tu sa lámal prvý beh.
python -c "import torch; assert torch.cuda.is_available(), 'CUDA vypadla po doinštalovaní'; print('CUDA v poriadku:', torch.cuda.get_device_name(0))"

cp -f "$SRC" "$EXPORT_DIR/$W"

for FMT in onnx engine; do
    echo
    echo "=========================================================="
    echo "  EXPORT -> $FMT"
    echo "=========================================================="
    if [ -e "$EXPORT_DIR/${BASE}.$FMT" ]; then
        echo "už zostavené, preskakujem: $EXPORT_DIR/${BASE}.$FMT"
        continue
    fi
    python -u tools/export_backends.py \
        --weights "$EXPORT_DIR/$W" --formats "$FMT" --imgsz 1280 \
        || echo "export $FMT zlyhal — ostatné kroky pokračujú"
done

# Export mohol vymeniť onnxruntime za CPU zostavu — pred meraniami kontrolujeme ešte raz.
python - <<'PY' || pip install --quiet --force-reinstall --no-deps onnxruntime-gpu
import sys
try:
    import onnxruntime as ort
    sys.exit(0 if "CUDAExecutionProvider" in ort.get_available_providers() else 1)
except Exception:
    sys.exit(1)
PY
python -c "import onnxruntime as ort; print('providery pred meraním:', ort.get_available_providers())"

echo
echo "###########################################################"
echo "#  Porovnanie backendov: čas a IoU na tých istých pároch"
echo "###########################################################"

for EXT in pt onnx engine; do
    M="$EXPORT_DIR/${BASE}.$EXT"
    if [ ! -e "$M" ]; then
        echo
        echo "--- $EXT: súbor chýba, preskakujem"
        continue
    fi
    echo
    echo "=========================================================="
    echo "  backend: $EXT   ($(du -h "$M" | cut -f1))"
    echo "=========================================================="

    echo "  -- rýchlosť --"
    YOLO26_SEG_WEIGHTS="$M" python -u tools/benchmark_pipeline.py \
        --pairs-root "$D" --limit 8 --device cuda \
        --method yolo26_seg --no-artifacts 2>&1 \
        | grep -E "^detektor|SPOLU medián|minimum|maximum|CIEĽ:" | sed 's|^|    |' \
        || echo "    meranie neprebehlo"

    echo "  -- kvalita (eval_cv, všetky páry) --"
    YOLO26_SEG_WEIGHTS="$M" python -u tools/eval_cv.py \
        --methods yolo26_seg --folds 5 --device auto \
        --dataset-root "$D" \
        --out-root "$PROJECT_DIR/results/eval_backend_$EXT" 2>&1 \
        | grep -E "yolo26_seg: IoU|POZOR" | sed 's|^|    |' \
        || echo "    vyhodnotenie neprebehlo"
done

echo
echo "###########################################################"
echo "#  .onnx sťahovať na notebook; .engine zostavovať lokálne"
echo "###########################################################"
ls -la "$EXPORT_DIR"
