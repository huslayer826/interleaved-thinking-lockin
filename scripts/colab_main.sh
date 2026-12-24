#!/usr/bin/env bash
# Runs on the VM. `dev` checks the vLLM path on dev items and is read before `test` is started.
#   colab_main.sh dev|test <model> [extra run_crossover flags]
set -euo pipefail
stage="$1"; m="$2"; shift 2
case "$stage" in
  dev) python scripts/run_crossover.py --model "$m" --split dev --limit 1 --policies keep strip --transplant --surprise --out "/content/out/dev_vllm_$m" "$@"
       python scripts/analyze_crossover.py "/content/out/dev_vllm_$m";;
  test) python scripts/run_crossover.py --model "$m" --split test --transplant --surprise --out "/content/out/test_$m" "$@";;
  *) echo "dev or test" >&2; exit 2;;
esac
