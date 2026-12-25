#!/bin/bash
#SBATCH --job-name=it-s2-e2-large
#SBATCH --partition=general
#SBATCH --gres=gpu:A40:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.out
#SBATCH --error=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.err

# Stage-2 Block E2 (>=32B scaling on fresh Crossover-v2) GAIVI template.
# DO NOT SUBMIT until `squeue -u omary` confirms clean GPU availability and Omar approves Stage-2 GPU runs.
# Override --gres=gpu:A40:4 and TP_SIZE=4 for 49B/70B/120B models.

set -euo pipefail

MODEL_KEY="${MODEL_KEY:-olmo-3-32b-think}"
HORIZON_MODE="${HORIZON_MODE:-extended_7turn}"
TP_SIZE="${TP_SIZE:-2}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:?Set SNAPSHOT_DIR to immutable snapshot under /data/omary/neurips27_interleaved_thinking/snapshots/}"
OUT_BASE="${OUT_BASE:-/data/omary/neurips27_interleaved_thinking/results/stage2/e2}"
VENV_PY="${VENV_PY:-/data/omary/plr_eval_asiaccs_20261117/shared/venv/bin/python}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEM="${GPU_MEM:-0.88}"

export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1

JOB_EXEC_TMP="/var/tmp/it_s2_e2_${SLURM_JOB_ID:-$$}"
export TMPDIR="${JOB_EXEC_TMP}/tmp"
export TRITON_CACHE_DIR="${JOB_EXEC_TMP}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_EXEC_TMP}/inductor"
export VLLM_CACHE_ROOT="${JOB_EXEC_TMP}/vllm_cache"
mkdir -p "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}"

HF_LOCAL=""
for cand in /scratch /var/tmp; do
  if [ -d "$cand" ] && [ -w "$cand" ]; then
    avail_gb=$(df -BG "$cand" | awk 'NR==2{gsub("G","",$4); print $4}')
    if [ "${avail_gb:-0}" -ge 80 ]; then
      HF_LOCAL="${cand}/it_hf_${SLURM_JOB_ID:-$$}"
      break
    fi
  fi
done
export HF_HOME="${HF_LOCAL:-${JOB_EXEC_TMP}/hf}"
mkdir -p "${HF_HOME}" "${OUT_BASE}" /data/omary/neurips27_interleaved_thinking/logs
trap 'rm -rf "${JOB_EXEC_TMP}" ${HF_LOCAL:+"$HF_LOCAL"}' EXIT

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Model: ${MODEL_KEY} | TP: ${TP_SIZE} | Mode: ${HORIZON_MODE} ==="
df -h /scratch /var/tmp /home /data 2>/dev/null || true
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv

# Mandatory non-Qwen allowlist + SM >= 8.0 Ampere+ check (exits cleanly on Titan/pre-Ampere).
PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" -c "
import sys
from itlock.models import validate_model_allowed, assert_ampere_or_newer, UnsupportedGPUError
spec = validate_model_allowed('${MODEL_KEY}')
print(f'Allowlist check passed: {spec.key} ({spec.hf_id}, {spec.params_b}B, {spec.arch})')
try:
    cc = assert_ampere_or_newer()
    print(f'GPU check passed: SM {cc[0]}.{cc[1]}')
except UnsupportedGPUError as e:
    print(f'GPU check aborted cleanly: {e}', file=sys.stderr)
    sys.exit(0)
"

cd "${SNAPSHOT_DIR}"
echo "=== Verify E2 Crossover-v2 dataset fingerprint (zero Stage-1 overlap) ==="
PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" scripts/stage2/build_e2_dataset.py \
    --out "${OUT_BASE}/manifest_${MODEL_KEY}.json"

echo "=== Ready for E2 vLLM rollout invocation (model=${MODEL_KEY}, tp=${TP_SIZE}, horizon=${HORIZON_MODE}) ==="
echo "=== NOTE: Wire live vLLM engine flag once Stage-2 GPU launch is cleared by Omar. ==="
