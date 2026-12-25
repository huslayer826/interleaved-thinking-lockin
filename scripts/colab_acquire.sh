#!/usr/bin/env bash
# Try for a GPU at a gentle pace, set the VM up and start the dev check, so it never bills idle.
# Gives up after 110 minutes. Leaves the A100 to other projects while they have a session.
#   MODEL=<model> colab_acquire.sh <stamp> <gpu> [<gpu> ...]      session names are it-ow-<gpu>-<stamp>
set -uo pipefail
cd "$(dirname "$0")/.."
: "${MODEL:?set MODEL}"; stamp="$1"; shift
end=$((SECONDS + 6600)); i=0
while [ $SECONDS -lt $end ]; do
  i=$((i + 1))
  for gpu in "$@"; do
    name="it-ow-$(echo "$gpu" | tr A-Z a-z)-$stamp"
    busy=$(bash scripts/colab.sh status 2>/dev/null | sed -n 's/.*Active assignments: \([0-9]*\).*/\1/p')
    if [ "$gpu" = A100 ] && [ "${busy:-0}" -gt 0 ]; then echo "[$(date +%H:%M:%S)] try $i A100 skipped, account busy"; continue; fi
    echo "[$(date +%H:%M:%S)] try $i $gpu"
    timeout 240 bash scripts/colab.sh new "$gpu" "$name" 2>&1 | grep -aE "READY|ready|503|rror|refus|reached" | tail -1 | cut -c1-90
    if bash scripts/colab.sh status 2>/dev/null | grep -q "$name"; then
      echo "ALLOCATED $name"
      bash scripts/colab.sh push "$name" 2>&1 | tail -1
      bash scripts/colab.sh sh "$name" "bash /content/itlock/scripts/colab_setup.sh" 2>&1 | tail -6
      bash scripts/colab.sh start "$name" dev "bash scripts/colab_main.sh dev $MODEL" && echo "DEV_STARTED $name"
      exit 0
    fi
  done
  sleep 240
done
echo "NO_CAPACITY"; exit 1
