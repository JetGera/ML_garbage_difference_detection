#!/bin/bash
# Inštalácia Miniconda a prostredia projekt-base na PERUN.
# Spúšťať NA LOGIN-UZLE (nie cez sbatch): tam je internet a nepočíta sa to do spotreby hodín.
#
#   bash ~/dp/jobs/setup_env.sh
#
# Skript je idempotentný: opakované spustenie nepokazí už nainštalované.
# Trvá ~10-20 minút (torch so závislosťami ~3 GB).

set -eu

CONDA_DIR="$HOME/miniconda3"
ENV_NAME="projekt-base"
PROJECT_DIR="/mnt/project/perun26011508"
YML="$HOME/dp/base.yml"

echo "=== 1. Miniconda ==="
if [ -d "$CONDA_DIR" ]; then
    echo "už nainštalovaná: $CONDA_DIR"
else
    echo "sťahujem inštalátor..."
    wget -q --show-progress https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
        -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$CONDA_DIR"
    rm -f /tmp/miniconda.sh
    echo "nainštalovaná v $CONDA_DIR"
fi

source "$CONDA_DIR/etc/profile.d/conda.sh"

echo
echo "=== 1b. Kanály a Terms of Service ==="
# Čerstvá conda odmieta pracovať, kým nie sú prijaté ToS kanálov Anaconda (pkgs/main, pkgs/r).
# Nepotrebujeme ich — base.yml sa zostavuje z conda-forge, — ale conda ich kontroluje pred rozborom súboru.
# Prijímame ToS a zároveň presúvame prioritu na conda-forge.
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r    2>/dev/null || true
conda config --add channels conda-forge 2>/dev/null || true
conda config --set channel_priority strict 2>/dev/null || true
echo "kanály:"; conda config --show channels

echo
echo "=== 2. Adresáre na PROJECT ==="
# Cache presúvame z HOME (kvóta 500 GB) na PROJECT.
mkdir -p "$PROJECT_DIR"/{datasets,weights,results,cache/torch,cache/huggingface,cache/ultralytics}
ls -d "$PROJECT_DIR"/*/

echo
echo "=== 3. Prostredie $ENV_NAME ==="
if [ ! -f "$YML" ]; then
    echo "CHYBA: nenájdený $YML"
    echo "Skopíruj z lokálneho stroja:"
    echo "  scp AI/projekt/conda_envs/base.yml perun:~/dp/"
    exit 1
fi

if conda env list | grep -qE "^$ENV_NAME\s"; then
    echo "prostredie už existuje, aktualizujem z base.yml..."
    conda env update -n "$ENV_NAME" -f "$YML" --prune
else
    conda env create -n "$ENV_NAME" -f "$YML"
fi

echo
echo "=== 4. Kontrola (CPU časť, GPU skontroluje sbatch) ==="
conda activate "$ENV_NAME"
python - <<'PY'
import torch, sys
print("python  ", sys.version.split()[0])
print("torch   ", torch.__version__, "| CUDA build:", torch.version.cuda)
print("cuda available (na login-uzle GPU nie je, False tu je norma):", torch.cuda.is_available())
ok = True
for m in ["ultralytics", "timm", "open_clip", "kornia", "cv2", "albumentations", "pycocotools"]:
    try:
        mod = __import__(m); print("  ok  ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("  FAIL", m, e); ok = False
print("SÚHRN:", "všetky importy prešli" if ok else "SÚ CHYBY IMPORTU")
PY

echo
echo "=== HOTOVO ==="
echo "Ďalej: sbatch ~/dp/jobs/smoke.sh  — skontroluje torch.cuda.is_available() na H200."
echo "Ak tam je False — ovládač (CUDA 13.0) neprijal zostavu cu132. Potom:"
echo "  sed -i 's|cu132|cu130|g' ~/dp/base.yml && bash ~/dp/jobs/setup_env.sh"
