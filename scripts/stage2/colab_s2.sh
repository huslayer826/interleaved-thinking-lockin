#!/usr/bin/env bash
# Hardened Stage-2 Colab helper (zero SSH SIGTTOU hangs, strict outer timeouts on EVERY call).
# Supports both Omar's account (`it-ow-*`, default config) and Friend's account (`it-fr-*`, via COLAB_CFG).
# Never touches any non-`it-` session.
#
# Usage:
#   COLAB_ACCOUNT=ow|fr scripts/stage2/colab_s2.sh <cmd> ...
#   new <L4|A100|A100-80GB|G4|H100> <session>
#   push <session> [extra_file ...]
#   exec <session> <bash_cmd> [timeout_sec]
#   start <session> <tag> <bash_cmd>
#   poll <session> <tag>
#   pull <session> <remote_dir> <local_dir>
#   stop <session>
#   status
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
export SSL_CERT_FILE=/etc/ssl/cert.pem

ACCOUNT="${COLAB_ACCOUNT:-ow}"
if [ "$ACCOUNT" = "fr" ]; then
  CFG="${COLAB_CFG:-$ROOT/.aris/local/colab_sessions_fr.json}"
  OAUTH="${COLAB_OAUTH:-}"
else
  CFG="${COLAB_CFG:-$ROOT/.aris/local/colab_sessions.json}"
  OAUTH="${COLAB_OAUTH:-}"
fi

c() {
  local extra=()
  [ -n "$OAUTH" ] && extra+=(-c "$OAUTH")
  colab --config "$CFG" "${extra[@]}" "$@"
}

own() {
  case "$1" in
    it-ow-*|it-fr-*) ;;
    *) echo "refusing: '$1' is not an it-ow-* or it-fr-* session" >&2; exit 2 ;;
  esac
}

run_py_bash() {
  local sess="$1" cmd="$2" tsec="${3:-120}"
  own "$sess"
  local py
  py=$(python3 - "$cmd" <<'PY'
import json, sys
cmd = sys.argv[1]
print(f"import subprocess, sys; r = subprocess.run(['bash', '-lc', {cmd!r}]); sys.exit(r.returncode)")
PY
)
  timeout "$tsec" colab --config "$CFG" ${OAUTH:+-c "$OAUTH"} exec -s "$sess" --timeout "$((tsec > 15 ? tsec - 10 : tsec))" <<< "$py"
}

case "${1:-}" in
  new)
    gpu="$2"; sess="$3"; own "$sess"
    case "$gpu" in
      L4|A100|G4|H100) timeout 180 c new -s "$sess" --gpu "$gpu" ;;
      A100-80GB) timeout 180 c new -s "$sess" --gpu A100 --high-mem ;;
      *) echo "unsupported gpu '$gpu' (use L4|A100|A100-80GB|G4|H100)" >&2; exit 2 ;;
    esac
    ;;
  push)
    sess="$2"; shift 2; own "$sess"
    git archive --format=tar.gz -o /tmp/itlock_s2_push.tgz HEAD -- itlock scripts tests pyproject.toml
    timeout 180 c upload -s "$sess" /tmp/itlock_s2_push.tgz /content/itlock.tgz
    moves=""
    for extra in "$@"; do
      base="$(basename "$extra")"
      timeout 180 c upload -s "$sess" "$extra" "/content/_in_$base"
      moves="$moves mv /content/_in_$base /content/inputs/$base &&"
    done
    run_py_bash "$sess" "mkdir -p /content/itlock /content/out /content/inputs && $moves tar xzf /content/itlock.tgz -C /content/itlock && echo $(git rev-parse HEAD) > /content/itlock/COMMIT && cat /content/itlock/COMMIT" 120
    ;;
  exec)
    run_py_bash "$2" "$3" "${4:-180}"
    ;;
  start)
    sess="$2"; tag="$3"; cmd="$4"; own "$sess"
    run_py_bash "$sess" "mkdir -p /content/out && cd /content/itlock && nohup env PYTHONPATH=. HF_HUB_ENABLE_HF_TRANSFER=1 PATH=/content/venv/bin:\$PATH bash -c '$cmd; echo \"EXIT \$?\"' > /content/out/$tag.log 2>&1 < /dev/null & sleep 1 && ps -ef | grep -E 'run_e|colab_setup' | grep -v grep | head -3" 90
    ;;
  poll)
    sess="$2"; tag="$3"; own "$sess"
    run_py_bash "$sess" "grep -aE '\[E[2345]\]|turn |wrote|DONE|EXIT|MASK VERIFICATION|Error|Traceback|SETUP_OK' /content/out/$tag.log | tail -10; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader" 60
    ;;
  pull)
    sess="$2"; rdir="$3"; ldir="$4"; own "$sess"
    mkdir -p "$ldir"
    run_py_bash "$sess" "cd '$rdir' && tar czf /tmp/itlock_s2_out.tgz ." 180
    timeout 240 c download -s "$sess" /tmp/itlock_s2_out.tgz /tmp/itlock_s2_out.tgz
    tar xzf /tmp/itlock_s2_out.tgz -C "$ldir"
    ls -la "$ldir"
    ;;
  stop)
    own "$2"
    timeout 60 c stop -s "$2"
    timeout 45 c usage | tail -3
    ;;
  status)
    timeout 45 c usage | tail -3
    timeout 45 c sessions | tail -8
    ;;
  *)
    echo "usage: $0 {new|push|exec|start|poll|pull|stop|status} ..." >&2
    exit 2
    ;;
esac
