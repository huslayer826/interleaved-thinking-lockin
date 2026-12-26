#!/usr/bin/env bash
# Detached Mac-side Colab supervisor for Paper 3 Stage-2 runs.
# Survives agent turn endings and server restarts (launch with `nohup ... </dev/null >/dev/null 2>&1 &`).
#
# Responsibilities:
#   1. Contacts our `it-ow-*` / `it-fr-*` VM every POLL_SEC (default 180s) via `timeout 60 colab exec`
#      so Colab never prunes an active run as idle.
#   2. Atomically syncs `cache.jsonl`, `*.jsonl.gz`, `*.jsonl`, `*.json` from REMOTE_DIR -> LOCAL_DIR
#      whenever any remote file grows (outer timeout 180s on every download).
#   3. Enforces hard wall-clock time limit (MAX_SEC), hard compute-unit cap (MAX_UNITS), and Mac low-battery
#      safety (<15% discharging).
#   4. Immediately performs a final sync and calls `colab stop -s <SESSION>` when `EXIT ` appears in the
#      remote log OR when any hard limit is reached. Never touches any non-`it-` session.
#
# Usage:
#   scripts/stage2/colab_supervisor.sh <session> <tag> <remote_out_dir> <local_out_dir> <max_sec> <max_units> [poll_sec]
set -uo pipefail

if [ "$#" -lt 6 ]; then
  echo "usage: $0 <session> <tag> <remote_out_dir> <local_out_dir> <max_sec> <max_units> [poll_sec]" >&2
  exit 2
fi

SESS="$1"
TAG="$2"
RDIR="$3"
LDIR="$4"
MAX_SEC="$5"
MAX_UNITS="$6"
POLL_SEC="${7:-180}"

case "$SESS" in
  it-ow-*|it-fr-*) ;;
  *) echo "refusing: '$SESS' is not an it-ow-* or it-fr-* session" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export SSL_CERT_FILE=/etc/ssl/cert.pem

mkdir -p "$LDIR" "$ROOT/.aris/local"
LOG="$ROOT/.aris/local/supervisor_${SESS}.log"
PIDFILE="$ROOT/.aris/local/supervisor_${SESS}.pid"
echo "$$" > "$PIDFILE"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >> "$LOG"
}

get_balance() {
  bash "$ROOT/scripts/stage2/colab_s2.sh" status 2>/dev/null | sed -n 's/.*balance: \([0-9.]*\).*/\1/p' | head -1
}

sync_remote_files() {
  local listing
  listing=$(bash "$ROOT/scripts/stage2/colab_s2.sh" exec "$SESS" \
    "find '$RDIR' -maxdepth 1 -type f \( -name 'cache.jsonl' -o -name '*.jsonl.gz' -o -name '*.jsonl' -o -name '*.json' \) -exec stat -c '%s %n' {} + 2>/dev/null || true" 60 2>/dev/null) || return 1
  local line rsize rpath base lpath lsize
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    rsize="${line%% *}"
    rpath="${line#* }"
    base="$(basename "$rpath")"
    lpath="$LDIR/$base"
    lsize=0
    [ -f "$lpath" ] && lsize=$(stat -f '%z' "$lpath" 2>/dev/null || echo 0)
    if [ "${rsize:-0}" -gt "${lsize:-0}" ]; then
      if bash "$ROOT/scripts/stage2/colab_s2.sh" pullfile "$SESS" "$rpath" "$lpath" >/dev/null 2>&1; then
        log "SYNCED $base (${lsize} -> ${rsize} bytes)"
      else
        log "WARN: failed to pull $base (will retry next cycle)"
      fi
    fi
  done <<< "$listing"
  return 0
}

stop_vm_cleanly() {
  local reason="$1"
  log "STOPPING $SESS (reason: $reason) — running final sync first"
  sync_remote_files || true
  bash "$ROOT/scripts/stage2/colab_s2.sh" pullfile "$SESS" "/content/out/${TAG}.log" "$LDIR/${TAG}.log" >/dev/null 2>&1 || true
  bash "$ROOT/scripts/stage2/colab_s2.sh" stop "$SESS" >> "$LOG" 2>&1 || true
  local end_bal
  end_bal="$(get_balance)"
  log "STOPPED $SESS | start_bal=${START_BAL:-?} end_bal=${end_bal:-?}"
  rm -f "$PIDFILE"
  exit 0
}

START_EPOCH=$(date +%s)
START_BAL="$(get_balance)"
log "SUPERVISOR_STARTED pid=$$ sess=$SESS tag=$TAG rdir=$RDIR ldir=$LDIR max_sec=$MAX_SEC max_units=$MAX_UNITS poll_sec=$POLL_SEC start_bal=${START_BAL:-?}"

MISSES=0
while true; do
  NOW=$(date +%s)
  ELAPSED=$((NOW - START_EPOCH))

  # 1. Check whether our session still exists and check compute-unit spend.
  STATUS_OUT=$(bash "$ROOT/scripts/stage2/colab_s2.sh" status 2>/dev/null || true)
  CUR_BAL=$(printf '%s\n' "$STATUS_OUT" | sed -n 's/.*balance: \([0-9.]*\).*/\1/p' | head -1)
  if [ -n "$STATUS_OUT" ] && ! printf '%s\n' "$STATUS_OUT" | grep -q "$SESS"; then
    log "SESSION_GONE $SESS (not listed in colab sessions); cur_bal=${CUR_BAL:-?}"
    rm -f "$PIDFILE"
    exit 0
  fi

  # 2. Keep-alive ping + check remote log & GPU utilization.
  PING_OUT=$(bash "$ROOT/scripts/stage2/colab_s2.sh" exec "$SESS" \
    "echo -n 'GPU='; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ' '; echo ''; grep -aE '\[E[2345]\]|DONE|EXIT |Error|Traceback' '/content/out/${TAG}.log' 2>/dev/null | tail -4" 60 2>&1)
  PING_RC=$?
  if [ "$PING_RC" -eq 0 ]; then
    MISSES=0
    ONE_LINE=$(printf '%s' "$PING_OUT" | tr '\n' ' ' | cut -c1-240)
    log "HEARTBEAT elapsed=${ELAPSED}s bal=${CUR_BAL:-?} | $ONE_LINE"
    sync_remote_files || true
    if printf '%s\n' "$PING_OUT" | grep -qE '(^|[[:space:]])EXIT [0-9]+'; then
      stop_vm_cleanly "remote_job_exited"
    fi
  else
    MISSES=$((MISSES + 1))
    log "WARN: heartbeat failed rc=$PING_RC misses=$MISSES"
    if [ "$MISSES" -ge 5 ]; then
      log "ERROR: 5 consecutive heartbeat misses; checking status and exiting"
      bash "$ROOT/scripts/stage2/colab_s2.sh" status >> "$LOG" 2>&1 || true
      rm -f "$PIDFILE"
      exit 3
    fi
  fi

  # 3. Enforce hard wall-clock cap.
  if [ "$ELAPSED" -ge "$MAX_SEC" ]; then
    stop_vm_cleanly "max_seconds_reached(${ELAPSED}s>=${MAX_SEC}s)"
  fi

  # 4. Enforce hard compute-unit cap (if balances are readable).
  if [ -n "${START_BAL:-}" ] && [ -n "${CUR_BAL:-}" ]; then
    OVER_CAP=$(python3 -c "print(1 if (${START_BAL} - ${CUR_BAL}) >= ${MAX_UNITS} else 0)" 2>/dev/null || echo 0)
    if [ "$OVER_CAP" = "1" ]; then
      stop_vm_cleanly "max_units_reached(start=${START_BAL},cur=${CUR_BAL},cap=${MAX_UNITS})"
    fi
  fi

  # 5. Mac battery safety net (if unplugged and <15% remaining, save + stop cleanly).
  BATT_OUT=$(pmset -g batt 2>/dev/null || true)
  if printf '%s\n' "$BATT_OUT" | grep -q "Battery Power"; then
    PCT=$(printf '%s\n' "$BATT_OUT" | sed -n 's/.*\t\([0-9]*\)%.*/\1/p' | head -1)
    if [ -n "${PCT:-}" ] && [ "$PCT" -le 15 ]; then
      stop_vm_cleanly "mac_battery_low(${PCT}%)"
    fi
  fi

  sleep "$POLL_SEC"
done
