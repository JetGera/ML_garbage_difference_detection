#!/bin/bash
# Skúšobná úloha PERUN: kontroluje GPU/ovládač, prostredie, internet z uzla,
# a dáva čísla na meranie modelu odpisovania gpu·h (pozri AI/hpc_plan.md, etapa 1).
#
# Spustenie z login-uzla z adresára ~/dp/jobs (adresár má byť ľahký —
# .activate_scratch ho kopíruje celý):
#   sbatch smoke.sh
# Account je už dosadený: perun26011508 (zistený cez `sshare -U`).

#SBATCH --job-name=smoke
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
# --qos nie je uvedený: na PERUN stačí account (overené 2026-09-06).
# Ak sa sbatch sťažuje na QOS — odkomentuj riadok nižšie:
# #SBATCH --qos=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00

set -u
START_TS=$(date +%s)

# Skript je bezpečný aj mimo SLURM: na login-uzle ukáže prostredie bez GPU sekcií.
JOBID="${SLURM_JOB_ID:-none}"
NODE_CPUS="${SLURM_CPUS_PER_TASK:-$(nproc)}"

section() { echo; echo "=================== $1 ==================="; }

# Spoločné premenné (cache na PROJECT, OMP, conda). Súbor je vedľa skriptu.
if [ -f "$HOME/dp/jobs/env.sh" ]; then
    set +u; source "$HOME/dp/jobs/env.sh"; set -u
    echo "env.sh pripojený: cache v $PROJECT_DIR/cache"
else
    echo "POZOR: ~/dp/jobs/env.sh sa nenašiel — cache pôjdu do HOME"
fi

section "JOB"
echo "JobID:     $JOBID"
echo "Node:      $(hostname)"
echo "Partition: ${SLURM_JOB_PARTITION:-<nie v SLURM>}"
echo "CPUs:      $NODE_CPUS"
echo "GPUs:      ${CUDA_VISIBLE_DEVICES:-<none>}"
[ "$JOBID" = "none" ] && echo "POZOR: spustené mimo SLURM. GPU časť nebude fungovať — použi: sbatch smoke.sh"
echo "Start:     $(date -Is)"

section "SCRATCH"
if [ "$JOBID" = "none" ]; then
    echo "mimo SLURM — scratch sa neaktivuje"
    ls -la "$HOME/.activate_scratch" 2>/dev/null || echo "súbor ~/.activate_scratch neexistuje"
elif [ -f "$HOME/.activate_scratch" ]; then
    set +u; source "$HOME/.activate_scratch"; set -u
    echo "SCRATCH_DIR=${SCRATCH_DIR:-<unset>}"
    echo "PWD=$(pwd)"
    df -h "$(pwd)" | tail -1
else
    echo "~/.activate_scratch sa nenašiel — pracujeme v $(pwd)"
fi

section "STORAGE"
for d in /mnt/home /mnt/project /mnt/scratch; do
    [ -e "$d" ] && echo "je    $d" || echo "nie   $d"
done
echo "-- náš projektový adresár:"
ls -la /mnt/project/perun26011508/ 2>/dev/null || echo "  /mnt/project/perun26011508 neexistuje alebo nie je prístup"
echo "-- náš scratch:"
ls -la /mnt/scratch/"$USER"/ 2>/dev/null || echo "  /mnt/scratch/$USER neexistuje (vytvorí sa pri prvom zápise)"
echo "HOME=$HOME"
quota 2>/dev/null | head -10 || true

section "GPU / DRIVER"
if command -v nvidia-smi >/dev/null 2>&1; then
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
nvidia-smi | grep -i "CUDA Version" || true
else
    echo "nvidia-smi nie je (login-uzol bez GPU — to je normálne)"
fi

section "CPU / RAM"
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Socket"
free -g | head -2

section "INTERNET (login alebo compute — pozri JobID vyššie)"
for url in https://pypi.org https://huggingface.co https://github.com https://repo.anaconda.com; do
    code=$(curl -sI --max-time 5 -o /dev/null -w '%{http_code}' "$url" || echo "000")
    if [ "$code" = "000" ]; then echo "NIE   $url"; else echo "ÁNO   $url (HTTP $code)"; fi
done
echo "proxy env: http_proxy=${http_proxy:-<unset>} https_proxy=${https_proxy:-<unset>}"

section "SLURM ACCOUNT / QOS"
sacctmgr -nP show assoc user="$USER" format=Account,QOS,Partition 2>/dev/null || echo "sacctmgr nedostupný"
sshare -U -o Account,User,RawUsage 2>/dev/null | head -5 || true

section "TOOLS"
for t in apptainer module uv conda python3 git rsync; do
    command -v "$t" >/dev/null 2>&1 && echo "je    $t -> $(command -v $t)" || echo "nie   $t"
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
    print("!!! GPU NIE JE VIDIEŤ — zostava cu132 nebola prijatá ovládačom CUDA 13.0, vráť sa na cu130")
for m in ["ultralytics", "timm", "open_clip", "kornia", "cv2", "albumentations", "pycocotools"]:
    try:
        mod = importlib.import_module(m); print("ok   ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("FAIL ", m, e)
PY
    else
        echo "prostredie projekt-base ešte nie je vytvorené — len systémové kontroly"
    fi
    set -u
else
    echo "Miniconda nie je nainštalovaná — len systémové kontroly"
fi

section "DONE"
END_TS=$(date +%s)
echo "End:      $(date -Is)"
echo "Elapsed:  $((END_TS-START_TS)) s  (~$(awk "BEGIN{printf \"%.3f\", ($END_TS-$START_TS)/3600}") h na 1 GPU)"
echo
echo "Na meranie odpisu spusti po dokončení:"
echo "  sacct -j $JOBID -o JobID,Elapsed,AllocTRES%60,State"
echo "a porovnaj prírastok v dashboarde portálu s Elapsed: ~Elapsed → za GPU, ~8×Elapsed → za uzol."
