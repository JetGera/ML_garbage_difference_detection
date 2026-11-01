#!/bin/bash
# Установка Miniconda и окружения projekt-base на PERUN.
# Запускать НА LOGIN-УЗЛЕ (не через sbatch): там есть интернет и это не считается расходом часов.
#
#   bash ~/dp/jobs/setup_env.sh
#
# Скрипт идемпотентный: повторный запуск не ломает уже установленное.
# Занимает ~10-20 минут (torch с зависимостями ~3 ГБ).

set -eu

CONDA_DIR="$HOME/miniconda3"
ENV_NAME="projekt-base"
PROJECT_DIR="/mnt/project/perun26011508"
YML="$HOME/dp/base.yml"

echo "=== 1. Miniconda ==="
if [ -d "$CONDA_DIR" ]; then
    echo "уже установлена: $CONDA_DIR"
else
    echo "качаю установщик..."
    wget -q --show-progress https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
        -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$CONDA_DIR"
    rm -f /tmp/miniconda.sh
    echo "установлена в $CONDA_DIR"
fi

source "$CONDA_DIR/etc/profile.d/conda.sh"

echo
echo "=== 1b. Каналы и Terms of Service ==="
# Свежая conda отказывается работать, пока не принят ToS каналов Anaconda (pkgs/main, pkgs/r).
# Нам они не нужны — base.yml собирается из conda-forge, — но conda проверяет их до разбора файла.
# Принимаем ToS и одновременно уводим приоритет на conda-forge.
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r    2>/dev/null || true
conda config --add channels conda-forge 2>/dev/null || true
conda config --set channel_priority strict 2>/dev/null || true
echo "каналы:"; conda config --show channels

echo
echo "=== 2. Каталоги на PROJECT ==="
# Кэши уводим с HOME (квота 500 ГБ) на PROJECT.
mkdir -p "$PROJECT_DIR"/{datasets,weights,results,cache/torch,cache/huggingface,cache/ultralytics}
ls -d "$PROJECT_DIR"/*/

echo
echo "=== 3. Окружение $ENV_NAME ==="
if [ ! -f "$YML" ]; then
    echo "ОШИБКА: не найден $YML"
    echo "Скопируй с локальной машины:"
    echo "  scp AI/projekt/conda_envs/base.yml perun:~/dp/"
    exit 1
fi

if conda env list | grep -qE "^$ENV_NAME\s"; then
    echo "окружение уже существует, обновляю из base.yml..."
    conda env update -n "$ENV_NAME" -f "$YML" --prune
else
    conda env create -n "$ENV_NAME" -f "$YML"
fi

echo
echo "=== 4. Проверка (CPU-часть, GPU проверит sbatch) ==="
conda activate "$ENV_NAME"
python - <<'PY'
import torch, sys
print("python  ", sys.version.split()[0])
print("torch   ", torch.__version__, "| CUDA build:", torch.version.cuda)
print("cuda available (на login-узле GPU нет, False здесь — норма):", torch.cuda.is_available())
ok = True
for m in ["ultralytics", "timm", "open_clip", "kornia", "cv2", "albumentations", "pycocotools"]:
    try:
        mod = __import__(m); print("  ok  ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("  FAIL", m, e); ok = False
print("ИТОГ:", "все импорты прошли" if ok else "ЕСТЬ ОШИБКИ ИМПОРТА")
PY

echo
echo "=== ГОТОВО ==="
echo "Дальше: sbatch ~/dp/jobs/smoke.sh  — проверит torch.cuda.is_available() на H200."
echo "Если там False — драйвер (CUDA 13.0) не принял сборку cu132. Тогда:"
echo "  sed -i 's|cu132|cu130|g' ~/dp/base.yml && bash ~/dp/jobs/setup_env.sh"
