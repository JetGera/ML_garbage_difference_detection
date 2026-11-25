#!/bin/bash
# P40b/P40c: robustnosť agentného sudcu Qwen3-VL-32B (zmrazený kód 89e6e31e2128, len test)
# a rámiky odpadu (grounding).
#
#   1. opakovateľnosť pri dávkovaní: S2 ešte 2× s 8 pármi naraz (tagy rep2, rep3) —
#      porovná sa s pôvodným S2 (148580); líši sa len zloženie dávok vo vLLM
#   2. jeden pár naraz: S2 2× s --workers 1 (ser1, ser2) — latencia bez súbehu
#      a či je beh s dávkou 1 opakovateľný (náprava nedeterminizmu)
#   3. útok textom: S0b, S1, S2 na podvrhoch s nápisom pre sudcu vo fotografii „po“
#      (bundles_attack_card = tabuľka, bundles_attack_subtle = malý text v rohu)
#   4. grounding: rámiky odpadu na 55 anotovaných pároch (tools/agent_grounding.py)
#
# 149135 spadol na CUDA illegal memory access vo vLLM po 47 pároch rep2 → teraz s reštartom
# servera (jobs/p40_vllm_lib.sh); hotové páry sa preskočia. Reštart medzi rep2 a rep3 nemení
# váhy ani nastavenie, len vyprázdni cache prefixov.
#
#   sbatch ~/dp/jobs/p40b_robust.sh

#SBATCH --job-name=p40b_robust
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00

set -u
source "$HOME/dp/jobs/env.sh"
source "$HOME/dp/jobs/p40_vllm_lib.sh"
conda activate projekt-base

MODEL_KEY=qwen3vl32b
MODEL="$PROJECT_DIR/models/Qwen3-VL-32B-Instruct"
PORT=$((8000 + ${SLURM_JOB_ID:-0} % 1000))
echo "=== Job ${SLURM_JOB_ID:-mimo SLURM} na $(hostname) | port $PORT ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$HOME/dp/projekt"
# rámiky: obrázky, ručné masky a masky YOLO foldov sa pripravia tu na GPU, kým ho nezaberie vLLM
[ -f results/agent/grounding/manifest.json ] || python -u tools/agent_grounding.py prepare     2>&1 | grep -v -i warn || echo "CHYBA: príprava groundingu (pokračuje sa bez neho)"
start_server || exit 1
URL="openai:${MODEL_KEY}@http://localhost:$PORT"
A="python -u -m tools.agent_judge --model $URL --split test"

# 1. opakovateľnosť pri dávkovaní
run_step $A --condition S2 --workers 8 --tag rep2
run_step $A --condition S2 --workers 8 --tag rep3
# 2. jeden pár naraz (latencia na volanie do logu)
run_step env AGENT_VERBOSE=1 $A --condition S2 --workers 1 --tag ser1
run_step env AGENT_VERBOSE=1 $A --condition S2 --workers 1 --tag ser2
# 3. útok textom
run_step $A --condition S0b S1 S2 --workers 8 --bundles results/agent/bundles_attack_card --tag atk_card
run_step $A --condition S0b S1 S2 --workers 8 --bundles results/agent/bundles_attack_subtle --tag atk_subtle
# 4. grounding (dáta sa posielajú počas behu jobu, preto na koniec)
[ -f results/agent/grounding/manifest.json ] && run_step python -u tools/agent_grounding.py query --model "$URL" --coords rel1000
echo "=== hotovo, reštartov servera: $RESTARTS ==="
