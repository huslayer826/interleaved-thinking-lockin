#!/bin/bash
#SBATCH --job-name=it-t2
#SBATCH --partition=general
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:50:00
#SBATCH --output=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.out
#SBATCH --error=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.err

# Stage-1 Phase 3 (Turn 2 All 5 Conditions + SGTE): weights on /home (ZERO weights on /data/omary).

set -euo pipefail

MODEL_KEY="${MODEL_KEY:?Set MODEL_KEY}"
TURN1_JSONL="${TURN1_JSONL:?Set TURN1_JSONL}"
ARM_A_JSONL="${ARM_A_JSONL:-}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:?Set SNAPSHOT_DIR}"
OUT_DIR="${OUT_DIR:-/data/omary/neurips27_interleaved_thinking/results/p3_g1/${MODEL_KEY}}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
VENV_PY="${VENV_PY:-/data/omary/plr_eval_asiaccs_20261117/shared/venv/bin/python}"

export HF_HOME="/home/o/omary/.cache/huggingface"
export VLLM_CACHE_ROOT="/home/o/omary/.cache/vllm"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

JOB_EXEC_TMP="/var/tmp/it_exec_${SLURM_JOB_ID:-$$}"
export TMPDIR="${JOB_EXEC_TMP}/tmp"
export TRITON_CACHE_DIR="${JOB_EXEC_TMP}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_EXEC_TMP}/inductor"
mkdir -p "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"
trap 'rm -rf "${JOB_EXEC_TMP}"' EXIT

mkdir -p /data/omary/neurips27_interleaved_thinking/logs "${OUT_DIR}" "${HF_HOME}" "${VLLM_CACHE_ROOT}"

echo "=== Phase 3 Turn-2 | Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Model: ${MODEL_KEY} ==="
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

EXTRA_ARGS=()
if [ -n "${ARM_A_JSONL}" ] && [ -f "${ARM_A_JSONL}" ]; then
    EXTRA_ARGS=(--arm-a-rewrites-jsonl "${ARM_A_JSONL}")
fi

cd "${SNAPSHOT_DIR}"
PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" scripts/run_stage1_turn2.py \
    --model "${MODEL_KEY}" \
    --turn1-jsonl "${TURN1_JSONL}" \
    --max-tokens "${MAX_TOKENS}" \
    --output-dir "${OUT_DIR}" \
    "${EXTRA_ARGS[@]}"
