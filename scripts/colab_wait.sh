#!/usr/bin/env bash
# Wait until a run on the VM writes its EXIT line, printing progress. colab_wait.sh <session> <tag>
cd "$(dirname "$0")/.."
end=$((SECONDS + 6900)); misses=0
while [ $SECONDS -lt $end ]; do
  sleep 120
  out=$(timeout 60 bash scripts/colab.sh log "$1" "$2" 1 2>/dev/null) || out=""
  if [ -z "$out" ]; then misses=$((misses + 1)); [ $misses -ge 5 ] && { echo "VM_UNREACHABLE"; exit 3; }; continue; fi
  misses=0; echo "[$(date +%H:%M)] $(echo "$out" | tr '\n' ' ' | cut -c1-160)"
  echo "$out" | grep -q '^EXIT' && exit 0
done
echo "STILL_RUNNING"
