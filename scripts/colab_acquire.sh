#!/usr/bin/env bash
# Try for a GPU at a gentle pace, set the VM up and start the dev check, so it never bills idle.
# Gives up after 110 minutes.
#   colab_acquire.sh <session> <gpu> [<gpu> ...]
set -uo pipefail
cd "$(dirname "$0")/.."
name="$1"; shift
end=$((SECONDS + 6600)); i=0
while [ $SECONDS -lt $end ]; do
  i=$((i + 1))
  for gpu in "$@"; do
    echo "[$(date +%H:%M:%S)] try $i $gpu"
    timeout 240 bash scripts/colab.sh new "$gpu" "$name" 2>&1 | grep -aE "READY|ready|503|rror|refus|reached|balance" | tail -2
    if bash scripts/colab.sh status 2>/dev/null | grep -q "$name"; then
      echo "ALLOCATED $gpu"
      bash scripts/colab.sh push "$name" 2>&1 | tail -1
      bash scripts/colab.sh sh "$name" "bash /content/itlock/scripts/colab_setup.sh" 2>&1 | tail -6
      bash scripts/colab.sh start "$name" dev "bash scripts/colab_main.sh dev gpt-oss-20b --effort medium" && echo "DEV_STARTED"
      exit 0
    fi
  done
  sleep 300
done
echo "NO_CAPACITY"; exit 1
