#!/usr/bin/env bash
# Prepare a Colab GPU VM: clean Python 3.12 environment, pinned vLLM, checked GPU generation.
set -euo pipefail
cd /content/itlock
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
command -v uv >/dev/null || pip install -q uv
[ -d /content/venv ] || uv venv -q --python 3.12 /content/venv
uv pip install -q --python /content/venv/bin/python "vllm==0.35.0" "transformers==5.25.1" openai-harmony scipy pytest hf_transfer
PYTHONPATH=. /content/venv/bin/python -m pytest -q tests/test_crossover.py 2>&1 | tail -2
/content/venv/bin/python - <<'P'
from itlock.models import assert_ampere_or_newer
print("compute capability", assert_ampere_or_newer())
P
echo SETUP_OK
