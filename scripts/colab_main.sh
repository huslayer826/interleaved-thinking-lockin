#!/usr/bin/env bash
# Runs on the VM: a short dev check of the vLLM path, then the frozen test split for one model.
#   colab_main.sh <model> [extra run_crossover flags]
set -euo pipefail
m="$1"; shift
python scripts/run_crossover.py --model "$m" --split dev --limit 1 --policies keep strip --transplant --surprise --out "/content/out/dev_vllm_$m" "$@"
python scripts/analyze_crossover.py "/content/out/dev_vllm_$m"
python scripts/run_crossover.py --model "$m" --split test --transplant --surprise --out "/content/out/test_$m" "$@"
