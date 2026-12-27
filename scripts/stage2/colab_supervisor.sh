#!/usr/bin/env bash
# Detached Mac-side Colab supervisor for Paper 3 Stage-2 runs.
# Survives agent turn endings and server restarts (launch with `nohup ... </dev/null >/dev/null 2>&1 &`).
# Launch immediately after `colab new` succeeds (before setup) so wall-clock caps track full VM lifetime.
#
# Fault-tolerance guarantees:
#   1. Treats the session as gone ONLY when `colab sessions` itself succeeds (rc=0) and omits `$SESS`
#      on 3 consecutive checks (`GONE_STREAK >= 3`). Failed `sessions` calls (e.g. VPN drops) count as
#      unknown and never cause early exit.
#   2. Never exits early on missed heartbeats; keeps retrying until the wall-clock/unit/battery cap,
#      then retries `colab stop` cleanly.
#   3. Uses fast HTTP file API (`colab ls` + `colab download`) to read `/content/out/<tag>.log` and
#      atomically sync `cache.jsonl` / `*.jsonl.gz` / `*.json` — works in ~1s even if the Jupyter
#      kernel is busy, and verifies byte size >= existing local file + `gzip -t` before replacing.
#   4. Strictly enforces `it-ow-*` / `it-fr-*` prefix and never touches any other paper's session.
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
STOP_RETRY_SLEEP_SEC="${SUPERVISOR_STOP_RETRY_SEC:-30}"

case "$SESS" in
  it-ow-*) export COLAB_ACCOUNT="${COLAB_ACCOUNT:-ow}" ;;
  it-fr-*) export COLAB_ACCOUNT="${COLAB_ACCOUNT:-fr}" ;;
  *) echo "refusing: '$SESS' is not an it-ow-* or it-fr-* session" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export SSL_CERT_FILE=/etc/ssl/cert.pem

mkdir -p "$LDIR" "$ROOT/.aris/local"
LOG="${SUPERVISOR_LOG:-$ROOT/.aris/local/supervisor_${SESS}.log}"
PIDFILE="${SUPERVISOR_PIDFILE:-$ROOT/.aris/local/supervisor_${SESS}.pid}"
echo "$$" > "$PIDFILE"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >> "$LOG"
}

get_balance() {
  local out rc
  out=$(bash "$ROOT/scripts/stage2/colab_s2.sh" balance 2>/dev/null)
  rc=$?
  if [ "$rc" -eq 0 ] && [ -n "$out" ]; then
    printf '%s' "$out"
  fi
}

sync_remote_files() {
  local names rc name lpath lsize
  names=$(bash "$ROOT/scripts/stage2/colab_s2.sh" ls "$SESS" "$RDIR" 2>/dev/null)
  rc=$?
  [ "$rc" -ne 0 ] && return 1
  while IFS= read -r name; do
    name="$(printf '%s' "$name" | tr -d '\r' | xargs)"
    [ -z "$name" ] && continue
    case "$name" in
      cache.jsonl|*.jsonl.gz|*.jsonl|*.json) ;;
      *) continue ;;
    esac
    lpath="$LDIR/$name"
    lsize=0
    [ -f "$lpath" ] && lsize=$(stat -f '%z' "$lpath" 2>/dev/null || stat -c '%s' "$lpath" 2>/dev/null || echo 0)
    # Only skip re-downloading already-finished immutable `.jsonl.gz` files once present locally (>0 bytes).
    case "$name" in
      *.jsonl.gz)
        if [ "${lsize:-0}" -gt 0 ]; then
          continue
        fi
        ;;
    esac
    if bash "$ROOT/scripts/stage2/colab_s2.sh" pullfile "$SESS" "$RDIR/$name" "$lpath" "$lsize" >/dev/null 2>&1; then
      local nsize
      nsize=$(stat -f '%z' "$lpath" 2>/dev/null || stat -c '%s' "$lpath" 2>/dev/null || echo 0)
      if [ "${nsize:-0}" -gt "${lsize:-0}" ]; then
        log "SYNCED $name (${lsize} -> ${nsize} bytes)"
      fi
    else
      log "WARN: pullfile failed/truncated for $name (kept existing ${lsize} bytes; will retry)"
    fi
  done <<< "$names"
  return 0
}

stop_vm_cleanly() {
  local reason="$1"
  log "STOPPING $SESS (reason: $reason) — running final sync first"
  sync_remote_files || true
  bash "$ROOT/scripts/stage2/colab_s2.sh" pullfile "$SESS" "/content/out/${TAG}.log" "$LDIR/${TAG}.log" 0 >/dev/null 2>&1 || true
  local stop_t0 now_s elapsed_stop attempt=0 confirmed=0 sess_out sess_rc
  local stop_limit="${SUPERVISOR_STOP_RETRY_MAX_SEC:-$MAX_SEC}"
  if [ -z "${SUPERVISOR_STOP_RETRY_MAX_SEC:-}" ] && [ "$stop_limit" -lt 60 ]; then
    stop_limit=60
  fi
  stop_t0=$(date +%s)
  while true; do
    attempt=$((attempt + 1))
    bash "$ROOT/scripts/stage2/colab_s2.sh" stop "$SESS" >> "$LOG" 2>&1 || true
    sess_out=$(bash "$ROOT/scripts/stage2/colab_s2.sh" sessions 2>/dev/null)
    sess_rc=$?
    if [ "$sess_rc" -eq 0 ] && ! printf '%s\n' "$sess_out" | grep -qF "$SESS"; then
      confirmed=1
      break
    fi
    now_s=$(date +%s)
    elapsed_stop=$((now_s - stop_t0))
    if [ "$elapsed_stop" -ge "$stop_limit" ]; then
      break
    fi
    log "WARN: stop not yet confirmed for $SESS (attempt=${attempt}, sessions_rc=${sess_rc}, elapsed=${elapsed_stop}s/${stop_limit}s); retrying in ${STOP_RETRY_SLEEP_SEC}s"
    sleep "$STOP_RETRY_SLEEP_SEC"
  done
  local end_bal
  end_bal="$(get_balance)"
  if [ "$confirmed" -eq 1 ]; then
    log "STOPPED $SESS (confirmed gone after ${attempt} attempt(s)) | start_bal=${START_BAL:-?} end_bal=${end_bal:-?}"
  else
    log "STOP_UNCONFIRMED $SESS (still listed or sessions unreachable after ${attempt} attempts / ${stop_limit}s) | start_bal=${START_BAL:-?} end_bal=${end_bal:-?}"
  fi
  rm -f "$PIDFILE"
  exit 0
}

START_EPOCH="${START_EPOCH_OVERRIDE:-$(date +%s)}"
START_BAL="${START_BAL_OVERRIDE:-$(get_balance)}"
log "SUPERVISOR_STARTED pid=$$ sess=$SESS tag=$TAG rdir=$RDIR ldir=$LDIR max_sec=$MAX_SEC max_units=$MAX_UNITS poll_sec=$POLL_SEC start_epoch=$START_EPOCH start_bal=${START_BAL:-?}"

GONE_STREAK=0
MISSES=0
while true; do
  NOW=$(date +%s)
  ELAPSED=$((NOW - START_EPOCH))

  # 1. Check sessions separately from usage; ONLY count absent when `sessions` succeeds (rc=0).
  SESS_OUT=$(bash "$ROOT/scripts/stage2/colab_s2.sh" sessions 2>/dev/null)
  SESS_RC=$?
  if [ "$SESS_RC" -eq 0 ]; then
    if printf '%s\n' "$SESS_OUT" | grep -qF "$SESS"; then
      GONE_STREAK=0
    else
      GONE_STREAK=$((GONE_STREAK + 1))
      log "WARN: sessions rc=0 without $SESS (gone_streak=${GONE_STREAK}/3)"
      if [ "$GONE_STREAK" -ge 3 ]; then
        CUR_BAL="$(get_balance)"
        log "SESSION_GONE $SESS (confirmed absent on 3 consecutive successful checks); cur_bal=${CUR_BAL:-?}"
        rm -f "$PIDFILE"
        exit 0
      fi
    fi
  else
    log "WARN: sessions check failed rc=$SESS_RC (treating as unknown, gone_streak=${GONE_STREAK}/3)"
  fi

  CUR_BAL="$(get_balance)"
  if [ -z "${START_BAL:-}" ] && [ -n "${CUR_BAL:-}" ]; then
    START_BAL="$CUR_BAL"
  fi

  # 2. Fast HTTP-based log check + incremental sync (works even if Jupyter kernel is busy!).
  LOG_OK=0
  if bash "$ROOT/scripts/stage2/colab_s2.sh" pullfile "$SESS" "/content/out/${TAG}.log" "$LDIR/${TAG}.log" 0 >/dev/null 2>&1; then
    LOG_OK=1
    MISSES=0
    PROG=$(grep -aE '\[E[2345]\]|DONE|EXIT |Error|Traceback|SETUP_OK' "$LDIR/${TAG}.log" 2>/dev/null | tail -3 | tr '\n' ' ' | cut -c1-220)
    log "HEARTBEAT elapsed=${ELAPSED}s bal=${CUR_BAL:-?} | ${PROG:-running}"
    sync_remote_files || true
    if grep -qE '(^|[[:space:]])EXIT [0-9]+' "$LDIR/${TAG}.log" 2>/dev/null; then
      stop_vm_cleanly "remote_job_exited"
    fi
  else
    # Fallback to lightweight exec ping if log file doesn't exist yet (or HTTP transient fail).
    PING_OUT=$(bash "$ROOT/scripts/stage2/colab_s2.sh" exec "$SESS" \
      "echo -n 'GPU='; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ' '; echo ''; [ -f '/content/out/${TAG}.log' ] && grep -aE '\[E[2345]\]|DONE|EXIT |Error|Traceback|SETUP_OK' '/content/out/${TAG}.log' 2>/dev/null | tail -4 || echo 'LOG_PENDING'" 30 2>&1)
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
      log "WARN: heartbeat failed rc=$PING_RC misses=$MISSES (continuing until cap or confirmation)"
    fi
  fi

  # Also touch kernel keep-alive lightly when log check succeeded (non-blocking 15s cap).
  if [ "$LOG_OK" -eq 1 ]; then
    bash "$ROOT/scripts/stage2/colab_s2.sh" exec "$SESS" "true" 20 >/dev/null 2>&1 || true
  fi

  # 3. Enforce hard wall-clock cap.
  if [ "$ELAPSED" -ge "$MAX_SEC" ]; then
    stop_vm_cleanly "max_seconds_reached(${ELAPSED}s>=${MAX_SEC}s)"
  fi

  # 4. Enforce hard compute-unit cap (when balances are readable).
  if [ -n "${START_BAL:-}" ] && [ -n "${CUR_BAL:-}" ]; then
    OVER_CAP=$(python3 -c "print(1 if (${START_BAL} - ${CUR_BAL}) >= ${MAX_UNITS} else 0)" 2>/dev/null || echo 0)
    if [ "$OVER_CAP" = "1" ]; then
      stop_vm_cleanly "max_units_reached(start=${START_BAL},cur=${CUR_BAL},cap=${MAX_UNITS})"
    fi
  fi

  # 5. Mac battery safety net (if unplugged and <=15% remaining, save + stop cleanly).
  BATT_OUT=$(pmset -g batt 2>/dev/null || true)
  if printf '%s\n' "$BATT_OUT" | grep -q "Battery Power"; then
    PCT=$(printf '%s\n' "$BATT_OUT" | sed -n 's/.*\t\([0-9]*\)%.*/\1/p' | head -1)
    if [ -n "${PCT:-}" ] && [ "$PCT" -le 15 ]; then
      stop_vm_cleanly "mac_battery_low(${PCT}%)"
    fi
  fi

  sleep "$POLL_SEC"
done
