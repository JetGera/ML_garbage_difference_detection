#!/bin/bash
# P10: экспорт весов в ONNX и TensorRT + таблица «бэкенд x время x IoU».
#
# Что здесь важно понимать про переносимость:
#   .pt     — переносим везде, где есть ultralytics и torch
#   .onnx   — переносим между машинами; ЭТО то, что едет на ноутбук с 8 ГБ VRAM
#   .engine — TensorRT, собран ПОД H200 и под её версию TensorRT; на RTX 4060
#             не запустится, его надо пересобрать локально из того же .onnx
#
# Поэтому замер .engine здесь — число для главы об оптимизации («сколько даёт
# TensorRT на серверной карте»), а не артефакт поставки.
#
# Два урока первого прогона (17.09.2026), заложенные в структуру скрипта:
#   1. Зависимости ставятся ЗАРАНЕЕ. Ultralytics доставил onnxruntime сам, посреди
#      экспорта, и после этого в том же процессе отвалилась CUDA
#      ("Invalid CUDA 'device=0' requested") — экспорт engine и все замеры упали.
#   2. Каждый формат и каждый замер — ОТДЕЛЬНЫЙ процесс. Тогда сбой одного шага
#      не уносит остальные, и состояние библиотек не протекает между шагами.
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

# Ultralytics ищет дистрибутив с именем "onnxruntime", не находит его (установлен
# onnxruntime-gpu, модуль тот же) и ставит CPU-сборку поверх — после чего ONNX
# считается на процессоре и замер висит часами. Автодоустановку выключаем.
export YOLO_AUTOINSTALL=false

W="${1:-p2_c6_s1_best.pt}"
BASE="${W%.pt}"
SRC="$PROJECT_DIR/weights/$W"
EXPORT_DIR="$PROJECT_DIR/weights/export"
D="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
mkdir -p "$EXPORT_DIR"

echo "###########################################################"
echo "#  P10: экспорт и сравнение бэкендов, $W"
echo "###########################################################"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch, ultralytics; print('torch', torch.__version__, '| ultralytics', ultralytics.__version__)"

echo
echo "--- зависимости экспорта (ставятся один раз в окружение) ---"
# Проверяем не наличие модуля, а наличие GPU-провайдера: пакеты onnxruntime и
# onnxruntime-gpu ставятся под одним именем, и CPU-сборка перекрывает GPU-сборку.
# Первый прогон из-за этого считал ONNX на процессоре и висел часами.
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
# TensorRT 11 новее, чем ожидает закреплённая ultralytics 8.4.53: в ней ещё
# используется NetworkDefinitionCreationFlag.EXPLICIT_BATCH, убранный в TRT 11.
# Поэтому версия закреплена на ветке 10.x.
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
            ver = " (версия не читается)"
    print("  %-14s %s%s" % (m, "есть" if spec else "НЕТ", ver))
PY
# После доустановки проверяем, что CUDA цела: именно здесь ломался первый прогон.
python -c "import torch; assert torch.cuda.is_available(), 'CUDA отвалилась после доустановки'; print('CUDA в порядке:', torch.cuda.get_device_name(0))"

cp -f "$SRC" "$EXPORT_DIR/$W"

for FMT in onnx engine; do
    echo
    echo "=========================================================="
    echo "  ЭКСПОРТ -> $FMT"
    echo "=========================================================="
    if [ -e "$EXPORT_DIR/${BASE}.$FMT" ]; then
        echo "уже собрано, пропуск: $EXPORT_DIR/${BASE}.$FMT"
        continue
    fi
    python -u tools/export_backends.py \
        --weights "$EXPORT_DIR/$W" --formats "$FMT" --imgsz 1280 \
        || echo "экспорт $FMT не удался — остальные шаги продолжаются"
done

# Экспорт мог подменить onnxruntime на CPU-сборку — проверяем ещё раз перед замерами.
python - <<'PY' || pip install --quiet --force-reinstall --no-deps onnxruntime-gpu
import sys
try:
    import onnxruntime as ort
    sys.exit(0 if "CUDAExecutionProvider" in ort.get_available_providers() else 1)
except Exception:
    sys.exit(1)
PY
python -c "import onnxruntime as ort; print('провайдеры перед замером:', ort.get_available_providers())"

echo
echo "###########################################################"
echo "#  Сравнение бэкендов: время и IoU на одних и тех же парах"
echo "###########################################################"

for EXT in pt onnx engine; do
    M="$EXPORT_DIR/${BASE}.$EXT"
    if [ ! -e "$M" ]; then
        echo
        echo "--- $EXT: файла нет, пропуск"
        continue
    fi
    echo
    echo "=========================================================="
    echo "  бэкенд: $EXT   ($(du -h "$M" | cut -f1))"
    echo "=========================================================="

    echo "  -- скорость --"
    YOLO26_SEG_WEIGHTS="$M" python -u tools/benchmark_pipeline.py \
        --pairs-root "$D" --limit 8 --device cuda \
        --method yolo26_seg --no-artifacts 2>&1 \
        | grep -E "^детектор|ИТОГО медиана|минимум|максимум|ЦЕЛЬ:" | sed 's|^|    |' \
        || echo "    замер не прошёл"

    echo "  -- качество (eval_cv, все пары) --"
    YOLO26_SEG_WEIGHTS="$M" python -u tools/eval_cv.py \
        --methods yolo26_seg --folds 5 --device auto \
        --dataset-root "$D" \
        --out-root "$PROJECT_DIR/results/eval_backend_$EXT" 2>&1 \
        | grep -E "yolo26_seg: IoU|ВНИМАНИЕ" | sed 's|^|    |' \
        || echo "    оценка не прошла"
done

echo
echo "###########################################################"
echo "#  .onnx забирать на ноутбук; .engine пересобирать локально"
echo "###########################################################"
ls -la "$EXPORT_DIR"
