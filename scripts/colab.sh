#!/usr/bin/env bash
# Colab helpers for this project only. Uses our own session file, A100/L4 only, and a hard budget.
#   colab.sh new <A100|L4> <name> | push <name> | sh <name> <cmd> | start <name> <tag> <cmd> | log <name> <tag> | pull <name> | stop <name> | status
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export SSL_CERT_FILE=/etc/ssl/cert.pem
CFG="$ROOT/.aris/local/colab_sessions.json"
FLOOR=200; START=876.86; CAP=120   # units: account floor, balance when this paper started, project cap
KEY="$ROOT/.aris/local/colab_key"; [ -f "$KEY" ] || ssh-keygen -q -t ed25519 -N "" -C itlock-colab -f "$KEY"
c() { colab --config "$CFG" "$@"; }
own() { case "$1" in it-ow-*) ;; *) echo "refusing: '$1' is not one of our sessions" >&2; exit 2;; esac; }
bal() { c usage 2>/dev/null | sed -n 's/.*balance: \([0-9.]*\).*/\1/p'; }
case "$1" in
  new) own "$3"; case "$2" in A100|L4) ;; *) echo "only A100 or L4 allowed" >&2; exit 2;; esac
       b=$(bal); python3 - "$b" $FLOOR $START $CAP <<'P'
import sys
b,f,s,c=map(float,sys.argv[1:]); assert b>f+10,"account floor reached"; assert s-b<c-5,"project cap reached"; print(f"balance {b}, spent at most {s-b:.1f} of {c:.0f}")
P
       c new -s "$3" --gpu "$2";;
  push) own "$2"; git archive --format=tar.gz -o /tmp/itlock_push.tgz HEAD -- itlock scripts tests pyproject.toml; timeout 180 colab --config "$CFG" upload -s "$2" /tmp/itlock_push.tgz /content/itlock.tgz
        timeout 180 colab --config "$CFG" ssh -i "$KEY" -s "$2" -- "mkdir -p /content/itlock /content/out && tar xzf /content/itlock.tgz -C /content/itlock && echo $(git rev-parse HEAD) > /content/itlock/COMMIT && cat /content/itlock/COMMIT";;
  sh) own "$2"; timeout 300 colab --config "$CFG" ssh -i "$KEY" -s "$2" -- "$3";;
  start) own "$2"; timeout 180 colab --config "$CFG" ssh -i "$KEY" -s "$2" -- "mkdir -p /content/out && cd /content/itlock && nohup env PYTHONPATH=. HF_HUB_ENABLE_HF_TRANSFER=1 PATH=/content/venv/bin:\$PATH bash -c '$4; echo \"EXIT \$?\"' > /content/out/$3.log 2>&1 < /dev/null & sleep 1";;
  log) own "$2"; c ssh -i "$KEY" -s "$2" -- "grep -aE 'turn |wrote|DONE|EXIT|Error|Traceback' /content/out/$3.log | tail -${4:-8}; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader";;
  pull) own "$2"; mkdir -p "$ROOT/results/raw/crossover"; c ssh -i "$KEY" -s "$2" -- "cd /content/out && tar czf /content/out.tgz ." ; c download -s "$2" /content/out.tgz /tmp/itlock_out.tgz; tar xzf /tmp/itlock_out.tgz -C "$ROOT/results/raw/crossover"; ls "$ROOT/results/raw/crossover";;
  keepalive) own "$2"; while c sessions 2>/dev/null | grep -q "$2"; do echo 'print(1)' | c exec -s "$2" --timeout 60 >/dev/null 2>&1 || true; sleep 240; done;;
  stop) own "$2"; c stop -s "$2"; c usage | tail -3;;
  status) c usage | tail -3; c sessions | tail -5;;
esac
