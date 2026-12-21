#!/bin/bash
#SBATCH --job-name=it-s1-template
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.out
#SBATCH --error=/data/omary/neurips27_interleaved_thinking/logs/%x-%j.err

# Stage-1 SLURM template (strict `it-` job prefix; NEVER edit deployed snapshot mid-run).
# DO NOT SUBMIT until Stage 0 is green and `squeue -u omary` confirms clean GPU slots.

set -euo pipefail

MODEL_KEY="${MODEL_KEY:?Set MODEL_KEY to an allowlisted model key (e.g. olmo-3-7b-think)}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:?Set SNAPSHOT_DIR to an immutable commit checkout under /data/omary/neurips27_interleaved_thinking/snapshots/}"
OUT_DIR="${OUT_DIR:-/data/omary/neurips27_interleaved_thinking/results/stage1/${MODEL_KEY}}"
VENV_PY="${VENV_PY:-/data/omary/plr_eval_asiaccs_20261117/shared/venv/bin/python}"

mkdir -p /data/omary/neurips27_interleaved_thinking/logs "${OUT_DIR}"

# Guard 1: Verify CUDA compute capability >= 8.0 (Ampere/A40/A100); exit cleanly if Titan/pre-Ampere.
"${VENV_PY}" -c "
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
PYTHONPATH="${SNAPSHOT_DIR}" "${VENV_PY}" scripts/run_stage1.py \
    --models "${MODEL_KEY}" \
    --backend hf \
    --sunk-tier medium \
    --output-dir "${OUT_DIR}"
