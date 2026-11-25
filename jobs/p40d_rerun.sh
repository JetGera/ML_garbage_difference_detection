#!/bin/bash
# P40d: prepočet úsekov S2_rep2/S2_rep3 pred pádom vLLM na gpu26.
#
# „CUDA illegal memory access“ (149135, 149767 — oba na gpu26) predchádzalo poškodené
# generovanie: rep3 pred pádom zmenil verdikt v 31 zo 44 párov (po reštarte 2 z 65),
# v dialógu nezmysly („action: BEFORE photo shows the BEFORE photo“) a tvrdenia, ktoré
# výstup nástroja neobsahuje. Úseky pred pádom sú odložené v S2_rep{2,3}_precrash.jsonl;
# tu sa dopočítajú (resume) na inom uzle. Pôvodné behy 32B (gpu24) nepadali.
#
#   sbatch ~/dp/jobs/p40d_rerun.sh

#SBATCH --job-name=p40d_rerun
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu26
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00

set -u
source "$HOME/dp/jobs/env.sh"
source "$HOME/dp/jobs/p40_vllm_lib.sh"
conda activate projekt-base

MODEL_KEY=qwen3vl32b
MODEL="$PROJECT_DIR/models/Qwen3-VL-32B-Instruct"
PORT=$((8000 + ${SLURM_JOB_ID:-0} % 1000))
echo "=== Job ${SLURM_JOB_ID:-mimo SLURM} na $(hostname) | port $PORT ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
start_server || exit 1
cd "$HOME/dp/projekt"
A="python -u -m tools.agent_judge --model openai:${MODEL_KEY}@http://localhost:$PORT --split test"
run_step $A --condition S2 --workers 8 --tag rep2
run_step $A --condition S2 --workers 8 --tag rep3
echo "=== hotovo, reštartov servera: $RESTARTS ==="
