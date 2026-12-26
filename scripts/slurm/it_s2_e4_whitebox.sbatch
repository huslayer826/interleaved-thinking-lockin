#!/bin/bash
#SBATCH --job-name=it-s2-e4-whitebox
#SBATCH --partition=general
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.out
#SBATCH --error=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.err

# Stage-2 Block E4 (White-Box Pure Transformer vs. Hybrid Mamba-2 SSM 4D KV-Masking) GAIVI template.
# DO NOT SUBMIT until `squeue -u omary` confirms clean GPU availability and Omar approves Stage-2 GPU runs.

set -euo pipefail

MODEL_KEY="${MODEL_KEY:-nemotron-nano-9b-v2}"
EPISODES_PATH="${EPISODES_PATH:-results/crossover/test_nemotron-nano-9b-v2/episodes.jsonl.gz}"
MAX_EPISODES="${MAX_EPISODES:-192}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:?Set SNAPSHOT_DIR to immutable snapshot under /data/omary/neurips27_interleaved_thinking/snapshots/}"
OUT_DIR="${OUT_DIR:-/data/omary/neurips27_interleaved_thinking/results/stage2/e4/${MODEL_KEY}}"
VENV_PY="${VENV_PY:-/data/omary/plr_eval_asiaccs_20261117/shared/venv/bin/python}"

export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1

JOB_EXEC_TMP="/var/tmp/it_s2_e4_${SLURM_JOB_ID:-$$}"
export TMPDIR="${JOB_EXEC_TMP}/tmp"
export TRITON_CACHE_DIR="${JOB_EXEC_TMP}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_EXEC_TMP}/inductor"
mkdir -p "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"

HF_LOCAL=""
for cand in /scratch /var/tmp; do
  if [ -d "$cand" ] && [ -w "$cand" ]; then
    avail_gb=$(df -BG "$cand" | awk 'NR==2{gsub("G","",$4); print $4}')
    if [ "${avail_gb:-0}" -ge 35 ]; then
      HF_LOCAL="${cand}/it_hf_${SLURM_JOB_ID:-$$}"
      break
    fi
  fi
done
export HF_HOME="${HF_LOCAL:-${JOB_EXEC_TMP}/hf}"
mkdir -p "${HF_HOME}" "${OUT_DIR}" /data/omary/neurips27_interleaved_thinking/logs
trap 'rm -rf "${JOB_EXEC_TMP}" ${HF_LOCAL:+"$HF_LOCAL"}' EXIT

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Model: ${MODEL_KEY} | Episodes: ${MAX_EPISODES} ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv

PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" -c "
import sys
from itlock.models import validate_model_allowed, assert_ampere_or_newer, UnsupportedGPUError
spec = validate_model_allowed('${MODEL_KEY}')
print(f'Allowlist check passed: {spec.key} ({spec.hf_id}, {spec.arch})')
try:
    cc = assert_ampere_or_newer()
    print(f'GPU check passed: SM {cc[0]}.{cc[1]}')
except UnsupportedGPUError as e:
    print(f'GPU check aborted cleanly: {e}', file=sys.stderr)
    sys.exit(0)
"

cd "${SNAPSHOT_DIR}"
PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" scripts/stage2/run_e4_whitebox.py \
    --model "${MODEL_KEY}" \
    --episodes "${EPISODES_PATH}" \
    --limit "${MAX_EPISODES}" \
    --out "${OUT_DIR}/e4_whitebox_${MODEL_KEY}.json"
echo "=== ALL_DONE E4 ${MODEL_KEY} ==="
