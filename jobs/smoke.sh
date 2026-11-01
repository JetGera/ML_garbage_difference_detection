#!/bin/bash
# Пробная задача PERUN: проверяет GPU/драйвер, окружение, интернет с узла,
# и даёт цифры для замера модели списания gpu·h (см. AI/hpc_plan.md, этап 1).
#
# Запуск с login-узла из каталога ~/dp/jobs (каталог должен быть лёгким —
# .activate_scratch копирует его целиком):
#   sbatch smoke.sh
# Account уже подставлен: perun26011508 (узнан через `sshare -U`).

#SBATCH --job-name=smoke
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
# --qos не указан: на PERUN достаточно account (проверено 2026-09-06).
# Если sbatch пожалуется на QOS — раскомментируй строку ниже:
# #SBATCH --qos=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00

set -u
START_TS=$(date +%s)

# Скрипт безопасен и вне SLURM: на login-узле покажет окружение без GPU-секций.
JOBID="${SLURM_JOB_ID:-none}"
NODE_CPUS="${SLURM_CPUS_PER_TASK:-$(nproc)}"

section() { echo; echo "=================== $1 ==================="; }

# Общие переменные (кэши на PROJECT, OMP, conda). Файл рядом со скриптом.
if [ -f "$HOME/dp/jobs/env.sh" ]; then
    set +u; source "$HOME/dp/jobs/env.sh"; set -u
    echo "env.sh подключён: кэши в $PROJECT_DIR/cache"
else
    echo "ВНИМАНИЕ: ~/dp/jobs/env.sh не найден — кэши пойдут в HOME"
fi

section "JOB"
echo "JobID:     $JOBID"
echo "Node:      $(hostname)"
echo "Partition: ${SLURM_JOB_PARTITION:-<не в SLURM>}"
echo "CPUs:      $NODE_CPUS"
echo "GPUs:      ${CUDA_VISIBLE_DEVICES:-<none>}"
[ "$JOBID" = "none" ] && echo "ВНИМАНИЕ: запущен вне SLURM. GPU-часть работать не будет — используй: sbatch smoke.sh"
echo "Start:     $(date -Is)"

section "SCRATCH"
if [ "$JOBID" = "none" ]; then
    echo "вне SLURM — scratch не активируется"
    ls -la "$HOME/.activate_scratch" 2>/dev/null || echo "файла ~/.activate_scratch нет"
elif [ -f "$HOME/.activate_scratch" ]; then
    set +u; source "$HOME/.activate_scratch"; set -u
    echo "SCRATCH_DIR=${SCRATCH_DIR:-<unset>}"
    echo "PWD=$(pwd)"
    df -h "$(pwd)" | tail -1
else
    echo "~/.activate_scratch не найден — работаем в $(pwd)"
fi

section "STORAGE"
for d in /mnt/home /mnt/project /mnt/scratch; do
    [ -e "$d" ] && echo "есть  $d" || echo "нет   $d"
done
echo "-- наш проектный каталог:"
ls -la /mnt/project/perun26011508/ 2>/dev/null || echo "  /mnt/project/perun26011508 не существует или нет доступа"
echo "-- наш scratch:"
ls -la /mnt/scratch/"$USER"/ 2>/dev/null || echo "  /mnt/scratch/$USER не существует (создастся при первой записи)"
echo "HOME=$HOME"
quota 2>/dev/null | head -10 || true

section "GPU / DRIVER"
if command -v nvidia-smi >/dev/null 2>&1; then
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
nvidia-smi | grep -i "CUDA Version" || true
else
    echo "nvidia-smi нет (login-узел без GPU — это нормально)"
fi

section "CPU / RAM"
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Socket"
free -g | head -2

section "INTERNET (login или compute — смотри JobID выше)"
for url in https://pypi.org https://huggingface.co https://github.com https://repo.anaconda.com; do
    code=$(curl -sI --max-time 5 -o /dev/null -w '%{http_code}' "$url" || echo "000")
    if [ "$code" = "000" ]; then echo "НЕТ   $url"; else echo "ДА    $url (HTTP $code)"; fi
done
echo "proxy env: http_proxy=${http_proxy:-<unset>} https_proxy=${https_proxy:-<unset>}"

section "SLURM ACCOUNT / QOS"
sacctmgr -nP show assoc user="$USER" format=Account,QOS,Partition 2>/dev/null || echo "sacctmgr недоступен"
sshare -U -o Account,User,RawUsage 2>/dev/null | head -5 || true

section "TOOLS"
for t in apptainer module uv conda python3 git rsync; do
    command -v "$t" >/dev/null 2>&1 && echo "есть  $t -> $(command -v $t)" || echo "нет   $t"
done
python3 --version 2>&1 || true

section "PYTHON ENV"
if command -v conda >/dev/null 2>&1 || [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ] && source "$HOME/miniconda3/etc/profile.d/conda.sh"
    set +u
    if conda env list | grep -q "projekt-base"; then
        conda activate projekt-base
        python - <<'PY'
import importlib, torch
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    x = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()
    import time; t=time.time()
    for _ in range(20): y = x @ x
    torch.cuda.synchronize()
    print(f"matmul 4096^2 x20: {time.time()-t:.2f}s")
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
else:
    print("!!! GPU НЕ ВИДНА — сборка cu132 не принята драйвером CUDA 13.0, откатывай на cu130")
for m in ["ultralytics", "timm", "open_clip", "kornia", "cv2", "albumentations", "pycocotools"]:
    try:
        mod = importlib.import_module(m); print("ok   ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("FAIL ", m, e)
PY
    else
        echo "окружение projekt-base ещё не создано — только системные проверки"
    fi
    set -u
else
    echo "Miniconda не установлена — только системные проверки"
fi

section "DONE"
END_TS=$(date +%s)
echo "End:      $(date -Is)"
echo "Elapsed:  $((END_TS-START_TS)) s  (~$(awk "BEGIN{printf \"%.3f\", ($END_TS-$START_TS)/3600}") h на 1 GPU)"
echo
echo "Для замера списания выполни после завершения:"
echo "  sacct -j $JOBID -o JobID,Elapsed,AllocTRES%60,State"
echo "и сравни прирост в дэшборде портала с Elapsed: ~Elapsed → за GPU, ~8×Elapsed → за узел."
