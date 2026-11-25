#!/bin/bash
# P40: jednorazová príprava — venv s vLLM a stiahnutie Qwen3-VL-32B-Instruct.
#
# vLLM sa inštaluje do vlastného venv (zamknuté projekt-base ani forensics sa nemenia);
# prináša si vlastný torch. Verzia je pripnutá a `pip freeze` ide do logu.
# Qwen2.5-VL-7B (P21) už leží v $PROJECT_DIR/models, sťahuje sa len 32B (~66 GB).
#
#   sbatch ~/dp/jobs/p40_vllm_setup.sh

#SBATCH --job-name=p40_setup
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base

VENV="$PROJECT_DIR/envs/vllm"
VLLM_VERSION="0.11.0"
MODEL_DIR="$PROJECT_DIR/models/Qwen3-VL-32B-Instruct"

if [ ! -x "$VENV/bin/python" ]; then
    python -m venv "$VENV"
fi
source "$VENV/bin/activate"
python -m pip install -q --upgrade pip
# transformers 5.x s vLLM 0.11 nejde (Qwen2Tokenizer bez all_special_tokens_extended,
# job 147809) — pripína sa posledná 4.x, ktorá už pozná Qwen3-VL.
python -m pip install -q "vllm==${VLLM_VERSION}" "transformers==4.57.1" "huggingface_hub<1.0"
python -m pip freeze > "$VENV/pip_freeze_p40.txt"
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, '| transformers', transformers.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"

if [ ! -f "$MODEL_DIR/config.json" ]; then
    huggingface-cli download Qwen/Qwen3-VL-32B-Instruct --local-dir "$MODEL_DIR"
fi
ls -la "$MODEL_DIR" | head -30
du -sh "$MODEL_DIR"
