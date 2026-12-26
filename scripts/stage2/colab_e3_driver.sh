#!/usr/bin/env bash
# Detached Mac-side acquisition + bootstrap driver for Paper 3 Stage-2 Block E3 (`gpt-oss-20b`, L4).
# Survives agent turn endings and server restarts.
#
# Guarantees:
#   - Requests ONLY 1x L4 (`it-ow-l4-1226r<N>`), spaced >=330s apart, strictly before CUTOFF_EPOCH.
#   - Checks AC power and `Active assignments: 0` before every attempt; stops on too-many-sessions.
#   - Immediately launches detached `colab_supervisor.sh` (max_sec=8400, max_units=8, poll=180)
#     as soon as the VM is READY (BEFORE upload/setup) so caps track full VM lifetime.
#   - Serializes all `colab` CLI calls via `colab_s2.sh`'s mutex lock (zero concurrent `colab` calls).
#   - Uploads saved `cache.jsonl` + `e3_1_swap.jsonl.gz` so E3 skips `e3_1_swap` and resumes cleanly.
#
# Usage:
#   nohup bash scripts/stage2/colab_e3_driver.sh [cutoff_epoch] [max_sec] [max_units] [space_sec] [start_try] </dev/null >/dev/null 2>&1 &
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export SSL_CERT_FILE=/etc/ssl/cert.pem

# Default cutoff: 2026-12-26 23:00:00 EST (local time).
DEFAULT_CUTOFF=$(python3 -c "import datetime; print(int(datetime.datetime(2026,12,26,23,0,0).timestamp()))")
CUTOFF_EPOCH="${1:-$DEFAULT_CUTOFF}"
MAX_SEC="${2:-8400}"
MAX_UNITS="${3:-8}"
SPACE_SEC="${4:-330}"
START_TRY="${5:-1}"

mkdir -p "$ROOT/.aris/local" "$ROOT/results/stage2_raw/e3_gpt-oss-20b"
LOG="${E3_DRIVER_LOG:-$ROOT/.aris/local/e3_driver.log}"
PIDFILE="${E3_DRIVER_PIDFILE:-$ROOT/.aris/local/e3_driver.pid}"
STATEFILE="${E3_STATEFILE:-$ROOT/.aris/local/e3_active_session.txt}"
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

  # Check AC power before allocating.
  if ! pmset -g batt 2>/dev/null | grep -q "AC Power"; then
    log "WAIT: Mac on battery power; sleeping ${SPACE_SEC}s"
    sleep "$SPACE_SEC"
    continue
  fi

  # Check Omar's account is idle (`Active assignments: 0`).
  ST=$(bash "$ROOT/scripts/stage2/colab_s2.sh" status 2>&1 || true)
  if ! printf '%s\n' "$ST" | grep -q "Active assignments: 0"; then
    ONE=$(printf '%s' "$ST" | tr '\n' ' ' | cut -c1-160)
    log "WAIT: account busy or status error ($ONE); sleeping ${SPACE_SEC}s"
    sleep "$SPACE_SEC"
    continue
  fi

  TRY=$((TRY + 1))
  SESS="it-ow-l4-1226r${TRY}"
  log "TRY_${TRY} requesting L4 session=$SESS"

  # Single 75s probe via colab_s2.sh mutex-protected `new_probe`.
  OUT=$(bash "$ROOT/scripts/stage2/colab_s2.sh" new_probe L4 "$SESS" 75 2>&1 || true)

  if printf '%s\n' "$OUT" | grep -qiE "precondition failed|too many active sessions"; then
    log "STOPPED_TOO_MANY_SESSIONS another paper holds the account; stopping retries"
    rm -f "$PIDFILE"
    exit 0
  fi

  # Confirm via `sessions` whether the VM is actually live.
  SESS_CHECK=$(bash "$ROOT/scripts/stage2/colab_s2.sh" sessions 2>&1 || true)
  if printf '%s\n' "$SESS_CHECK" | grep -qF "$SESS"; then
    START_TS=$(date '+%Y-%m-%d %H:%M:%S %Z')
    START_BAL=$(bash "$ROOT/scripts/stage2/colab_s2.sh" balance 2>/dev/null || echo "?")
    log "ALLOCATED session=$SESS start='$START_TS' balance=$START_BAL"
    printf 'session=%s\nstart=%s\nbalance=%s\n' "$SESS" "$START_TS" "$START_BAL" > "$STATEFILE"

    # 1. Start detached supervisor IMMEDIATELY (BEFORE upload & setup!) so 8400s clock tracks full VM lifetime.
    nohup bash "$ROOT/scripts/stage2/colab_supervisor.sh" \
      "$SESS" e3_gpt20b /content/out/e3_gpt-oss-20b "$ROOT/results/stage2_raw/e3_gpt-oss-20b" \
      "$MAX_SEC" "$MAX_UNITS" 180 </dev/null >/dev/null 2>&1 &
    SUP_PID=$!
    log "SUPERVISOR_LAUNCHED pid=$SUP_PID sess=$SESS max_sec=$MAX_SEC max_units=$MAX_UNITS"
    printf 'supervisor_pid=%s\n' "$SUP_PID" >> "$STATEFILE"

    # 2. Push code + Stage-1 gpt-oss-20b episodes.
    log "PUSHING code + Stage-1 episodes to $SESS"
    if ! bash "$ROOT/scripts/stage2/colab_s2.sh" push "$SESS" "$ROOT/results/crossover/test_gpt-oss-20b/episodes.jsonl.gz" >> "$LOG" 2>&1; then
      log "WARN: push failed once, retrying"
      sleep 5
      bash "$ROOT/scripts/stage2/colab_s2.sh" push "$SESS" "$ROOT/results/crossover/test_gpt-oss-20b/episodes.jsonl.gz" >> "$LOG" 2>&1 || true
    fi

    # 3. Upload saved resume files (`cache.jsonl` + `e3_1_swap.jsonl.gz`) so E3 skips e3_1_swap and reuses cache.
    for rf in cache.jsonl e3_1_swap.jsonl.gz; do
      if [ -f "$ROOT/results/stage2_raw/e3_gpt-oss-20b/$rf" ]; then
        log "UPLOADING resume file $rf"
        bash "$ROOT/scripts/stage2/colab_s2.sh" pushfile "$SESS" \
          "$ROOT/results/stage2_raw/e3_gpt-oss-20b/$rf" \
          "/content/out/e3_gpt-oss-20b/$rf" >> "$LOG" 2>&1 || true
      fi
    done

    # 4. Launch setup + E3 as ONE detached VM job (never blocks colab_cli.lock; uses explicit venv python;
    #    E3 runs ONLY if colab_setup.sh succeeds; all setup + E3 logs land in /content/out/e3_gpt20b.log).
    log "STARTING detached setup + run_e3_live.py on $SESS"
    REMOTE_CMD="bash scripts/colab_setup.sh && /content/venv/bin/python scripts/stage2/run_e3_live.py --model gpt-oss-20b --split test --studies e3_1_swap e3_4_cueswap e3_3_stress e3_2_wait e3_2_effort e3_3_sampling --stage1-episodes /content/inputs/episodes.jsonl.gz --effort medium --max-model-len 16384 --gpu-mem 0.90 --max-tokens 4096 --max-steps 8 --out /content/out/e3_gpt-oss-20b"
    STARTED_OK=0
    for s_try in 1 2 3; do
      if bash "$ROOT/scripts/stage2/colab_s2.sh" start "$SESS" e3_gpt20b "$REMOTE_CMD" >> "$LOG" 2>&1; then
        STARTED_OK=1
        break
      fi
      log "WARN: start attempt $s_try failed on $SESS; retrying in 5s"
      sleep 5
    done
    if [ "$STARTED_OK" -ne 1 ]; then
      log "ERROR: failed to launch detached job on $SESS after 3 attempts; stopping VM cleanly"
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
