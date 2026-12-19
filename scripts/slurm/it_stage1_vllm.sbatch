#!/bin/bash
#SBATCH --job-name=it-s1-vllm
#SBATCH --partition=general
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.out
#SBATCH --error=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.err

# Stage-1 vLLM Runner (strict `it-` prefix; Ampere+ A40/A100 only; immutable snapshot).

set -euo pipefail

MODEL_KEY="${MODEL_KEY:?Set MODEL_KEY (olmo-3-7b-think | r1-distill-llama-8b | nemotron-nano-9b-v2 | phi-4-reasoning | gpt-oss-20b)}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:?Set SNAPSHOT_DIR to immutable snapshot under /data/omary/neurips27_interleaved_thinking/snapshots/}"
OUT_DIR="${OUT_DIR:-/data/omary/neurips27_interleaved_thinking/results/stage1/${MODEL_KEY}}"
BFCL_CACHE="${BFCL_CACHE:-/data/omary/neurips27_interleaved_thinking/data/bfcl_v3}"
VENV_PY="${VENV_PY:-/data/omary/plr_eval_asiaccs_20261117/shared/venv/bin/python}"

export HF_HOME="${HF_HOME:-/data/omary/neurips27_interleaved_thinking/hf_cache}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/data/omary/neurips27_interleaved_thinking/vllm_cache}"
export TOKENIZERS_PARALLELISM=false

# GAIVI /tmp is mounted noexec; route Triton/TorchInductor JIT .so caches to an executable job-scoped /var/tmp dir.
JOB_EXEC_TMP="/var/tmp/it_exec_${SLURM_JOB_ID:-$$}"
export TMPDIR="${JOB_EXEC_TMP}/tmp"
export TRITON_CACHE_DIR="${JOB_EXEC_TMP}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_EXEC_TMP}/inductor"
mkdir -p "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"
trap 'rm -rf "${JOB_EXEC_TMP}"' EXIT

mkdir -p /data/omary/neurips27_interleaved_thinking/logs "${OUT_DIR}" "${BFCL_CACHE}" "${HF_HOME}" "${VLLM_CACHE_ROOT}"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Model: ${MODEL_KEY} ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv

# Mandatory SM >= 8.0 check (exit cleanly on Titan/1080Ti).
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

cd "${SNAPSHOT_DIR}"
PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" scripts/run_stage1_vllm.py \
    --model "${MODEL_KEY}" \
    --output-dir "${OUT_DIR}" \
    --bfcl-cache-dir "${BFCL_CACHE}"
