#!/usr/bin/env bash
# Detached Mac-side acquisition + bootstrap driver for Paper 3 Stage-2 Block E4
# (`Nemotron-Nano-9B-v2`, 1x L4 24GB, pre-registered copy_index=0 -> 96 paired conflict episodes).
#
# Guarantees:
#   - Requests ONLY 1x L4 (`it-ow-l4-e4r<N>`), spaced >=330s apart, strictly before CUTOFF_EPOCH.
#   - Checks AC power and `Active assignments: 0` before every attempt; stops on too-many-sessions.
#   - Launches detached HTTP-sync `colab_supervisor.sh` IMMEDIATELY upon allocation (BEFORE upload/setup)
#     with exact grant caps (`max_sec`, `max_units`).
#   - Uploads Stage-1 Nemotron episodes + any saved `e4_records.jsonl` for clean resume.
#   - Launches `bash scripts/colab_setup.sh && /content/venv/bin/python scripts/stage2/run_e4_whitebox.py ...`
#     as ONE detached VM job (`Popen(close_fds=True)`) with built-in cache check, mask check, and
#     4-episode startup timing gate (`--max-budget-sec 9600`).
#
# Usage:
#   nohup bash scripts/stage2/colab_e4_driver.sh [cutoff_epoch] [max_sec] [max_units] [space_sec] [start_try] </dev/null >/dev/null 2>&1 &
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export SSL_CERT_FILE=/etc/ssl/cert.pem

DEFAULT_CUTOFF=$(python3 -c "import time; print(int(time.time()) + 7200)")
CUTOFF_EPOCH="${1:-$DEFAULT_CUTOFF}"
MAX_SEC="${2:-10500}"
MAX_UNITS="${3:-8.2}"
SPACE_SEC="${4:-330}"
START_TRY="${5:-1}"

mkdir -p "$ROOT/.aris/local" "$ROOT/results/stage2_raw/e4_nemotron-nano-9b-v2"
LOG="${E4_DRIVER_LOG:-$ROOT/.aris/local/e4_driver.log}"
PIDFILE="${E4_DRIVER_PIDFILE:-$ROOT/.aris/local/e4_driver.pid}"
STATEFILE="${E4_STATEFILE:-$ROOT/.aris/local/e4_active_session.txt}"
echo "$$" > "$PIDFILE"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >> "$LOG"
}

log "DRIVER_STARTED pid=$$ cutoff_epoch=$CUTOFF_EPOCH max_sec=$MAX_SEC max_units=$MAX_UNITS space_sec=$SPACE_SEC start_try=$START_TRY"

TRY=$((START_TRY - 1))
while true; do
  NOW=$(date +%s)
  if [ "$NOW" -ge "$CUTOFF_EPOCH" ]; then
    log "STOPPED_AT_CUTOFF no_gpu_acquired tries=$TRY"
    rm -f "$PIDFILE"
    exit 0
  fi

  if ! pmset -g batt 2>/dev/null | grep -q "AC Power"; then
    log "WAIT: Mac on battery power; sleeping ${SPACE_SEC}s"
    sleep "$SPACE_SEC"
    continue
  fi

  ST=$(bash "$ROOT/scripts/stage2/colab_s2.sh" status 2>&1 || true)
  if ! printf '%s\n' "$ST" | grep -q "Active assignments: 0"; then
    ONE=$(printf '%s' "$ST" | tr '\n' ' ' | cut -c1-160)
    log "WAIT: account busy or status error ($ONE); sleeping ${SPACE_SEC}s"
    sleep "$SPACE_SEC"
    continue
  fi

  TRY=$((TRY + 1))
  SESS="it-ow-l4-e4r${TRY}"
  log "TRY_${TRY} requesting L4 session=$SESS"

  OUT=$(bash "$ROOT/scripts/stage2/colab_s2.sh" new_probe L4 "$SESS" 75 2>&1 || true)
  if printf '%s\n' "$OUT" | grep -qiE "precondition failed|too many active sessions"; then
    log "STOPPED_TOO_MANY_SESSIONS another paper holds the account; stopping retries"
    rm -f "$PIDFILE"
    exit 0
  fi

  SESS_CHECK=$(bash "$ROOT/scripts/stage2/colab_s2.sh" sessions 2>&1 || true)
  if printf '%s\n' "$SESS_CHECK" | grep -qF "$SESS"; then
    START_TS=$(date '+%Y-%m-%d %H:%M:%S %Z')
    START_BAL=$(bash "$ROOT/scripts/stage2/colab_s2.sh" balance 2>/dev/null || echo "?")
    log "ALLOCATED session=$SESS start='$START_TS' balance=$START_BAL"
    printf 'session=%s\nstart=%s\nbalance=%s\n' "$SESS" "$START_TS" "$START_BAL" > "$STATEFILE"

    # 1. Start detached HTTP-sync supervisor IMMEDIATELY (BEFORE upload & setup!) so caps track full VM lifetime.
    nohup bash "$ROOT/scripts/stage2/colab_supervisor.sh" \
      "$SESS" e4_nemo9b /content/out/e4_nemotron-nano-9b-v2 "$ROOT/results/stage2_raw/e4_nemotron-nano-9b-v2" \
      "$MAX_SEC" "$MAX_UNITS" 180 </dev/null >/dev/null 2>&1 &
    SUP_PID=$!
    log "SUPERVISOR_LAUNCHED pid=$SUP_PID sess=$SESS max_sec=$MAX_SEC max_units=$MAX_UNITS"
    printf 'supervisor_pid=%s\n' "$SUP_PID" >> "$STATEFILE"

    # 2. Push code + Stage-1 Nemotron episodes.
    log "PUSHING code + Stage-1 Nemotron episodes to $SESS"
    if ! bash "$ROOT/scripts/stage2/colab_s2.sh" push "$SESS" "$ROOT/results/crossover/test_nemotron-nano-9b-v2/episodes.jsonl.gz" >> "$LOG" 2>&1; then
      log "WARN: push failed once, retrying"
      sleep 5
      bash "$ROOT/scripts/stage2/colab_s2.sh" push "$SESS" "$ROOT/results/crossover/test_nemotron-nano-9b-v2/episodes.jsonl.gz" >> "$LOG" 2>&1 || true
    fi

    # 3. Upload any saved `e4_records.jsonl` for resume.
    if [ -f "$ROOT/results/stage2_raw/e4_nemotron-nano-9b-v2/e4_records.jsonl" ]; then
      log "UPLOADING resume file e4_records.jsonl"
      bash "$ROOT/scripts/stage2/colab_s2.sh" pushfile "$SESS" \
        "$ROOT/results/stage2_raw/e4_nemotron-nano-9b-v2/e4_records.jsonl" \
        "/content/out/e4_nemotron-nano-9b-v2/e4_records.jsonl" >> "$LOG" 2>&1 || true
    fi

    # 4. Launch setup + E4 as ONE detached VM job (`Popen(close_fds=True)` -> instant return, no lock hold).
    log "STARTING detached setup + run_e4_whitebox.py on $SESS"
    REMOTE_CMD="bash scripts/colab_setup.sh && /content/venv/bin/python scripts/stage2/run_e4_whitebox.py --model nemotron-nano-9b-v2 --episodes /content/inputs/episodes.jsonl.gz --split test --copy-index 0 --strip-batch-size 4 --timing-gate-episodes 4 --max-budget-sec 9600 --max-new-tokens 2048 --out /content/out/e4_nemotron-nano-9b-v2"
    STARTED_OK=0
    for s_try in 1 2 3; do
      if bash "$ROOT/scripts/stage2/colab_s2.sh" start "$SESS" e4_nemo9b "$REMOTE_CMD" >> "$LOG" 2>&1; then
        STARTED_OK=1
        break
      fi
      log "WARN: start attempt $s_try failed on $SESS; retrying in 5s"
      sleep 5
    done
    if [ "$STARTED_OK" -ne 1 ]; then
      log "ERROR: failed to launch detached E4 job on $SESS after 3 attempts; stopping VM cleanly"
      bash "$ROOT/scripts/stage2/colab_s2.sh" stop "$SESS" >> "$LOG" 2>&1 || true
    fi

    log "DRIVER_HANDOFF_COMPLETE sess=$SESS sup_pid=$SUP_PID"
    rm -f "$PIDFILE"
    exit 0
  fi

  SUMMARY=$(printf '%s\n' "$OUT" | grep -aE 'Response:|WARNING|Error|Exception' | tail -2 | tr '\n' ' ' | cut -c1-180)
  log "TRY_${TRY} no_capacity ($SUMMARY); sleeping ${SPACE_SEC}s"
  sleep "$SPACE_SEC"
done
