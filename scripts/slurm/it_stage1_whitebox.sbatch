#!/bin/bash
#SBATCH --job-name=it-s1-wb
#SBATCH --partition=general
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.out
#SBATCH --error=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.err

# Stage-1 White-Box Mechanistic & Causal KV-Dampening Runner (`it-` prefix; SM >= 8.0).

set -euo pipefail

MODEL_KEY="${MODEL_KEY:?Set MODEL_KEY (olmo-3-7b-think | r1-distill-llama-8b | nemotron-nano-9b-v2)}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:?Set SNAPSHOT_DIR to immutable snapshot}"
OUT_DIR="${OUT_DIR:-/data/omary/neurips27_interleaved_thinking/results/stage1_whitebox/${MODEL_KEY}}"
TURN1_JSONL="${TURN1_JSONL:-/data/omary/neurips27_interleaved_thinking/results/stage1/${MODEL_KEY}/${MODEL_KEY}_medium_turn1.jsonl}"
VENV_PY="${VENV_PY:-/data/omary/plr_eval_asiaccs_20261117/shared/venv/bin/python}"

export HF_HOME="${HF_HOME:-/data/omary/neurips27_interleaved_thinking/hf_cache}"
export TOKENIZERS_PARALLELISM=false

JOB_EXEC_TMP="/var/tmp/it_exec_${SLURM_JOB_ID:-$$}"
export TMPDIR="${JOB_EXEC_TMP}/tmp"
export TRITON_CACHE_DIR="${JOB_EXEC_TMP}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_EXEC_TMP}/inductor"
mkdir -p "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"
trap 'rm -rf "${JOB_EXEC_TMP}"' EXIT

mkdir -p /data/omary/neurips27_interleaved_thinking/logs "${OUT_DIR}" "${HF_HOME}"

echo "=== White-Box | Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Model: ${MODEL_KEY} ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv

PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" -c "
import sys
from itlock.models import assert_ampere_or_newer, UnsupportedGPUError
try:
    cc = assert_ampere_or_newer()
    print(f'GPU check passed: SM {cc[0]}.{cc[1]}')
except UnsupportedGPUError as e:
    print(f'GPU check aborted cleanly: {e}', file=sys.stderr)
    sys.exit(0)
"

TURN1_ARGS=()
if [ -f "${TURN1_JSONL}" ]; then
    TURN1_ARGS=(--turn1-jsonl "${TURN1_JSONL}")
fi

cd "${SNAPSHOT_DIR}"
PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" scripts/run_stage1_whitebox.py \
    --model "${MODEL_KEY}" \
    --output-dir "${OUT_DIR}" \
    "${TURN1_ARGS[@]}"
