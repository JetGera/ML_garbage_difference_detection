#!/bin/bash
# P40f: vLLM 0.33 v samostatnom venv (envs/vllm033) pre DeepSeek-V4.1-Flash-1017 a Qwen3.8-27B —
# vLLM 0.11 (envs/vllm, behy P40–P40e) ich architektúry nepozná. Starý venv sa nemení.
# Beží na GPU uzle, aby hneď overil CUDA a ovládač. Po úspechu vytvorí envs/vllm033/OK.
#SBATCH --job-name=p40f_setup
#SBATCH --output=%x_%j.out
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
VENV="$PROJECT_DIR/envs/vllm033"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
[ -x "$VENV/bin/python" ] || python -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install -q --upgrade pip uv
uv pip install "vllm==0.33.0" --torch-backend auto
# FlashInfer JIT (sampling) potrebuje nvcc v jednej verzii s hlavičkami runtime 13.2 (torch cu132):
# s nvcc 13.5 „CUDA compiler and CUDA toolkit headers are incompatible“, s nvvm 13.5 ptxas „.version 9.5“
uv pip install "nvidia-cuda-nvcc==13.2.*" "nvidia-nvvm==13.2.*" "nvidia-cuda-crt==13.2.*" ninja
python -m pip freeze > "$VENV/pip_freeze_p40f.txt"
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, '| transformers', transformers.__version__, '| torch', torch.__version__, '| cuda', torch.version.cuda, torch.cuda.is_available()); assert torch.cuda.is_available()"
touch "$VENV/OK"
echo "=== hotovo ==="
