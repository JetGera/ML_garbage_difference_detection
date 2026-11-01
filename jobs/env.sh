#!/bin/bash
# Общие переменные окружения для всех задач на PERUN.
# Подключать первой строкой после #SBATCH:  source ~/dp/jobs/env.sh
#
# Зачем: HOME имеет квоту 500 ГБ и его .config оказался недоступен на запись,
# поэтому все кэши и настройки библиотек уводим на PROJECT.

export PROJECT_DIR=/mnt/project/perun26011508

# Кэши весов. Без них каждая задача качает модели заново.
export TORCH_HOME="$PROJECT_DIR/cache/torch"
export HF_HOME="$PROJECT_DIR/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"

# Ultralytics пишет settings.json и датасеты; ~/.config недоступен на запись,
# без этой переменной уедет в /tmp и потеряется между задачами.
export YOLO_CONFIG_DIR="$PROJECT_DIR/cache/ultralytics"

# Matplotlib и прочие ~/.cache-потребители.
export MPLCONFIGDIR="$PROJECT_DIR/cache/matplotlib"
export XDG_CACHE_HOME="$PROJECT_DIR/cache/xdg"

mkdir -p "$TORCH_HOME" "$HF_HUB_CACHE" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

# Потоки под выделенные ядра, иначе OpenMP займёт все 128 и будет драться сам с собой.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export KMP_DUPLICATE_LIB_OK=TRUE

# Conda
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi

# Отпечаток кода: короткий хеш от всех .py проекта. Печатается в каждом логе,
# поэтому по результату всегда видно, каким кодом он получен.
#
# Зачем: 17.09.2026 обнаружилось, что на кластере три файла отставали от локальных —
# поиск пар видел 52 сцены вместо 55, а бюджет масок был 400 МБ вместо 2 ГБ, из-за чего
# маски на плотных сценах считались в пониженном разрешении. Все прогоны P1-P4 шли
# с этим, и заметить было нечем: логи не фиксировали версию кода.
if [ -d "$HOME/dp/projekt" ]; then
    export CODE_FINGERPRINT=$(cd "$HOME/dp/projekt" &&         find launcher tools metrics api -name '*.py' -not -path '*__pycache__*' 2>/dev/null         | LC_ALL=C sort | xargs md5sum 2>/dev/null | LC_ALL=C sort | md5sum | cut -c1-12)
    echo "код: $CODE_FINGERPRINT  (сверять с выводом tools/code_fingerprint.py локально)"
fi
