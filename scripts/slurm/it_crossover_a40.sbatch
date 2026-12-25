#!/bin/bash
#SBATCH --job-name=it-xover-phi4
#SBATCH --partition=general
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.out
#SBATCH --error=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.err

# Crossover benchmark runner on GAIVI 1x A40 (strict it- prefix, immutable snapshot, ephemeral local HF cache).

set -euo pipefail

MODEL_KEY="${MODEL_KEY:-phi-4-reasoning}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:?Set SNAPSHOT_DIR to immutable snapshot under /data/omary/neurips27_interleaved_thinking/snapshots/}"
OUT_BASE="${OUT_BASE:-/data/omary/neurips27_interleaved_thinking/results/crossover}"
VENV_PY="${VENV_PY:-/data/omary/plr_eval_asiaccs_20261117/shared/venv/bin/python}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEM="${GPU_MEM:-0.90}"

export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1

# Pick ephemeral local scratch for executable JIT caches and HF weights so /home and /data quotas stay untouched.
JOB_EXEC_TMP="/var/tmp/it_exec_${SLURM_JOB_ID:-$$}"
export TMPDIR="${JOB_EXEC_TMP}/tmp"
export TRITON_CACHE_DIR="${JOB_EXEC_TMP}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_EXEC_TMP}/inductor"
export VLLM_CACHE_ROOT="${JOB_EXEC_TMP}/vllm_cache"
mkdir -p "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}"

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
if [ -n "$HF_LOCAL" ]; then
  export HF_HOME="${HF_LOCAL}"
else
  # Fallback only if /home has enough room; otherwise fail cleanly before filling quota.
  export HF_HOME="${JOB_EXEC_TMP}/hf"
fi
mkdir -p "${HF_HOME}" "${OUT_BASE}" /data/omary/neurips27_interleaved_thinking/logs
trap 'rm -rf "${JOB_EXEC_TMP}" ${HF_LOCAL:+"$HF_LOCAL"}' EXIT

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Model: ${MODEL_KEY} | HF_HOME: ${HF_HOME} ==="
df -h /scratch /var/tmp /home /data 2>/dev/null || true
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
echo "=== Stage 1/2: dev check (${MODEL_KEY}) ==="
PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" scripts/run_crossover.py \
    --model "${MODEL_KEY}" --split dev --limit 1 --policies keep strip \
    --transplant --surprise --max-model-len "${MAX_MODEL_LEN}" --gpu-mem "${GPU_MEM}" \
    --out "${OUT_BASE}/dev_vllm_${MODEL_KEY}"
PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" scripts/analyze_crossover.py "${OUT_BASE}/dev_vllm_${MODEL_KEY}"
PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" - "${OUT_BASE}/dev_vllm_${MODEL_KEY}/episodes.jsonl.gz" <<'PY'
import gzip, json, sys
recs = [json.loads(l) for l in gzip.open(sys.argv[1], "rt")]
vis = [r for r in recs if r["results"] == "visible" and r["policy"] == "keep"]
sub = sum(r["status"] == "submitted" for r in vis) / max(1, len(vis))
print(f"dev sanity: keep|visible submitted={sub:.2f} (n={len(vis)})")
assert sub >= 0.5, f"aborting test run: dev keep|visible submission rate too low ({sub:.2f})"
PY

echo "=== Stage 2/2: held-out test run (${MODEL_KEY}) ==="
PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" scripts/run_crossover.py \
    --model "${MODEL_KEY}" --split test \
    --transplant --surprise --max-model-len "${MAX_MODEL_LEN}" --gpu-mem "${GPU_MEM}" \
    --out "${OUT_BASE}/test_${MODEL_KEY}"
PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" scripts/analyze_crossover.py "${OUT_BASE}/test_${MODEL_KEY}"
echo "=== ALL_DONE ${MODEL_KEY} ==="
