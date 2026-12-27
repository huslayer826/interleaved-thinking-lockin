#!/usr/bin/env bash
# Detached Mac-side waiter + acquisition + bootstrap driver for Paper 3 Stage-2 Block E4
# (`Nemotron-Nano-9B-v2`, 1x L4 24GB, pre-registered copy_index=0 -> 96 paired conflict episodes).
#
# Supports BOTH Omar's account (`COLAB_ACCOUNT=ow`, prefix `it-ow-l4-e4r<N>`) and the expiring
# friend's account (`COLAB_ACCOUNT=fr`, prefix `it-fr-l4-e4r<N>`, `--auth adc` + isolated session file).
#
# Protocol guarantees:
#   1. Pre-search wait gate (`E4_WAIT_GATE=1`, default 1):
#      - For `ow`: waits until `! pgrep -f authority.colab.driver` AND `Active assignments: 0`
#        hold on 2 consecutive checks `WAIT_POLL_SEC` (300s) apart.
#      - For `fr`: verifies balance < 500 (sanity check confirming friend's ~365-unit account, NOT Omar's),
#        and waits until `! pgrep -f 'run_confidence\.py|run_e1\.py'` AND `Active assignments: 0`
#        hold on 2 consecutive checks `WAIT_POLL_SEC` (300s) apart.
#   2. Never issues a request after CUTOFF_EPOCH (default 2026-12-27 04:30:00 EST) or past
#      SEARCH_WINDOW_SEC (default 7200s) from search start; clamps supervisor max_sec so the VM
#      is guaranteed off before HARD_VM_OFF_EPOCH (default 2026-12-27 07:30:00 EST).
#   3. Retries `colab sessions` until it gets a clear rc=0 answer; after every `new_probe` (even
#      on timeout) AND whenever the account appears busy, checks whether an `it-<acct>-l4-e4r*`
#      session of ours already exists and adopts it immediately with `colab_supervisor.sh`.
#   4. Launches HTTP-sync `colab_supervisor.sh` IMMEDIATELY (before upload/setup) with `COLAB_ACCOUNT`
#      propagated and runs `colab_setup.sh` + optional prebuilt-wheel fast Mamba kernels +
#      `run_e4_whitebox.py` (with 4-episode timing gate `--max-budget-sec 9600`) as ONE detached VM job.
#
# Usage:
#   COLAB_ACCOUNT=fr|ow nohup bash scripts/stage2/colab_e4_driver.sh [cutoff_epoch] [max_sec] [max_units] [space_sec] [start_try] </dev/null >/dev/null 2>&1 &
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export SSL_CERT_FILE=/etc/ssl/cert.pem

ACCOUNT="${COLAB_ACCOUNT:-ow}"
case "$ACCOUNT" in
  ow|fr) export COLAB_ACCOUNT="$ACCOUNT" ;;
  *) echo "unsupported COLAB_ACCOUNT='$ACCOUNT' (use ow|fr)" >&2; exit 2 ;;
esac
PREFIX="it-${ACCOUNT}-l4-e4r"

DEFAULT_CUTOFF=$(python3 -c "import datetime; print(int(datetime.datetime(2026,12,27,4,30,0).timestamp()))")
DEFAULT_VM_OFF=$(python3 -c "import datetime; print(int(datetime.datetime(2026,12,27,7,30,0).timestamp()))")
CUTOFF_EPOCH="${1:-$DEFAULT_CUTOFF}"
MAX_SEC="${2:-10500}"
MAX_UNITS="${3:-8.2}"
SPACE_SEC="${4:-330}"
START_TRY="${5:-1}"
HARD_VM_OFF_EPOCH="${E4_HARD_VM_OFF_EPOCH:-$DEFAULT_VM_OFF}"
SEARCH_WINDOW_SEC="${E4_SEARCH_WINDOW_SEC:-7200}"
WAIT_GATE="${E4_WAIT_GATE:-${E4_WAIT_FOR_P2:-1}}"
WAIT_POLL_SEC="${E4_WAIT_POLL_SEC:-300}"

mkdir -p "$ROOT/.aris/local" "$ROOT/results/stage2_raw/e4_nemotron-nano-9b-v2"
LOG="${E4_DRIVER_LOG:-$ROOT/.aris/local/e4_driver_${ACCOUNT}.log}"
PIDFILE="${E4_DRIVER_PIDFILE:-$ROOT/.aris/local/e4_driver_${ACCOUNT}.pid}"
STATEFILE="${E4_STATEFILE:-$ROOT/.aris/local/e4_active_session_${ACCOUNT}.txt}"
echo "$$" > "$PIDFILE"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >> "$LOG"
}

get_clear_sessions() {
  local out rc attempt
  for attempt in 1 2 3 4 5; do
    out=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" sessions 2>/dev/null)
    rc=$?
    if [ "$rc" -eq 0 ]; then
      printf '%s\n' "$out"
      return 0
    fi
    log "WARN: sessions check failed rc=$rc (attempt ${attempt}/5); retrying in 10s"
    sleep 10
  done
  return 1
}

find_own_e4_session() {
  local sess_list="$1"
  printf '%s\n' "$sess_list" | grep -oE "${PREFIX}[0-9]+" | head -1 || true
}

verify_account_balance_guard() {
  local bal
  bal=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" balance 2>/dev/null || true)
  if [ "$ACCOUNT" = "fr" ] && [ -n "$bal" ]; then
    local ok
    ok=$(python3 -c "print(1 if float('$bal') < 500.0 else 0)" 2>/dev/null || echo 0)
    if [ "$ok" != "1" ]; then
      log "ERROR: COLAB_ACCOUNT=fr balance=${bal} looks like Omar's account (>=500); refusing to proceed!"
      rm -f "$PIDFILE"
      exit 3
    fi
  fi
  log "ACCOUNT_VERIFIED account=$ACCOUNT prefix=$PREFIX balance=${bal:-?}"
}

bootstrap_and_handoff() {
  local sess="$1"
  local start_ts start_bal now_s eff_max_sec sup_pid remote_cmd s_try started_ok
  start_ts=$(date '+%Y-%m-%d %H:%M:%S %Z')
  start_bal=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" balance 2>/dev/null || echo "?")
  now_s=$(date +%s)
  eff_max_sec="$MAX_SEC"
  if [ "$HARD_VM_OFF_EPOCH" -gt "$now_s" ]; then
    local rem=$((HARD_VM_OFF_EPOCH - now_s - 120))
    if [ "$rem" -lt "$eff_max_sec" ]; then
      eff_max_sec="$rem"
    fi
  else
    eff_max_sec=60
  fi
  [ "$eff_max_sec" -lt 60 ] && eff_max_sec=60

  log "ALLOCATED account=$ACCOUNT session=$sess start='$start_ts' balance=$start_bal eff_max_sec=$eff_max_sec max_units=$MAX_UNITS"
  printf 'account=%s\nsession=%s\nstart=%s\nbalance=%s\neff_max_sec=%s\n' "$ACCOUNT" "$sess" "$start_ts" "$start_bal" "$eff_max_sec" > "$STATEFILE"

  # 1. Start detached HTTP-sync supervisor IMMEDIATELY (BEFORE upload & setup!) with COLAB_ACCOUNT set.
  COLAB_ACCOUNT="$ACCOUNT" nohup bash "$ROOT/scripts/stage2/colab_supervisor.sh" \
    "$sess" e4_nemo9b /content/out/e4_nemotron-nano-9b-v2 "$ROOT/results/stage2_raw/e4_nemotron-nano-9b-v2" \
    "$eff_max_sec" "$MAX_UNITS" 180 </dev/null >/dev/null 2>&1 &
  sup_pid=$!
  log "SUPERVISOR_LAUNCHED pid=$sup_pid account=$ACCOUNT sess=$sess max_sec=$eff_max_sec max_units=$MAX_UNITS"
  printf 'supervisor_pid=%s\n' "$sup_pid" >> "$STATEFILE"

  # 2. Push code + Stage-1 Nemotron episodes.
  log "PUSHING code + Stage-1 Nemotron episodes to $sess"
  if ! COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" push "$sess" "$ROOT/results/crossover/test_nemotron-nano-9b-v2/episodes.jsonl.gz" >> "$LOG" 2>&1; then
    log "WARN: push failed once, retrying"
    sleep 5
    COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" push "$sess" "$ROOT/results/crossover/test_nemotron-nano-9b-v2/episodes.jsonl.gz" >> "$LOG" 2>&1 || true
  fi

  # 3. Upload any saved `e4_records.jsonl` for resume.
  if [ -f "$ROOT/results/stage2_raw/e4_nemotron-nano-9b-v2/e4_records.jsonl" ]; then
    log "UPLOADING resume file e4_records.jsonl"
    COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" pushfile "$sess" \
      "$ROOT/results/stage2_raw/e4_nemotron-nano-9b-v2/e4_records.jsonl" \
      "/content/out/e4_nemotron-nano-9b-v2/e4_records.jsonl" >> "$LOG" 2>&1 || true
  fi

  # 4. Launch setup + optional prebuilt-wheel fast Mamba kernels + E4 as ONE detached VM job (`Popen`).
  log "STARTING detached setup + run_e4_whitebox.py on $sess"
  remote_cmd="bash scripts/colab_setup.sh && (uv pip install -q --python /content/venv/bin/python --only-binary=:all: causal-conv1d mamba-ssm 2>&1 || echo '[E4] no prebuilt mamba/conv1d wheel; using torch fallback') && /content/venv/bin/python scripts/stage2/run_e4_whitebox.py --model nemotron-nano-9b-v2 --episodes /content/inputs/episodes.jsonl.gz --split test --copy-index 0 --strip-batch-size 4 --timing-gate-episodes 4 --max-budget-sec 9600 --max-new-tokens 2048 --out /content/out/e4_nemotron-nano-9b-v2"
  started_ok=0
  for s_try in 1 2 3; do
    if COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" start "$sess" e4_nemo9b "$remote_cmd" >> "$LOG" 2>&1; then
      started_ok=1
      break
    fi
    log "WARN: start attempt $s_try failed on $sess; retrying in 5s"
    sleep 5
  done
  if [ "$started_ok" -ne 1 ]; then
    log "ERROR: failed to launch detached E4 job on $sess after 3 attempts; stopping VM cleanly"
    COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" stop "$sess" >> "$LOG" 2>&1 || true
  fi

  log "DRIVER_HANDOFF_COMPLETE account=$ACCOUNT sess=$sess sup_pid=$sup_pid"
  rm -f "$PIDFILE"
  exit 0
}

log "DRIVER_STARTED pid=$$ account=$ACCOUNT prefix=$PREFIX cutoff_epoch=$CUTOFF_EPOCH hard_vm_off=$HARD_VM_OFF_EPOCH max_sec=$MAX_SEC max_units=$MAX_UNITS space_sec=$SPACE_SEC start_try=$START_TRY wait_gate=$WAIT_GATE"
verify_account_balance_guard

# Phase 0: Wait until BOTH priority-owner process absent AND Active assignments: 0 hold on 2 checks ~5m apart.
if [ "$WAIT_GATE" = "1" ]; then
  CLEAR_STREAK=0
  while [ "$CLEAR_STREAK" -lt 2 ]; do
    NOW=$(date +%s)
    if [ "$NOW" -ge "$CUTOFF_EPOCH" ]; then
      log "STOPPED_AT_CUTOFF while waiting for priority owner to clear"
      rm -f "$PIDFILE"
      exit 0
    fi
    OWNER_LIVE=0
    if [ "$ACCOUNT" = "fr" ]; then
      if pgrep -f "run_confidence\.py|run_e1\.py" >/dev/null 2>&1; then
        OWNER_LIVE=1
      fi
    else
      if pgrep -f "authority\.colab\.driver" >/dev/null 2>&1; then
        OWNER_LIVE=1
      fi
    fi
    ST=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" status 2>&1 || true)
    ACC_FREE=0
    if printf '%s\n' "$ST" | grep -q "Active assignments: 0"; then
      ACC_FREE=1
    fi
    if [ "$OWNER_LIVE" -eq 0 ] && [ "$ACC_FREE" -eq 1 ]; then
      CLEAR_STREAK=$((CLEAR_STREAK + 1))
      log "WAIT_GATE clear check ${CLEAR_STREAK}/2 (account=$ACCOUNT owner_proc=0, active_assignments=0)"
      if [ "$CLEAR_STREAK" -lt 2 ]; then
        sleep "$WAIT_POLL_SEC"
      fi
    else
      CLEAR_STREAK=0
      log "WAIT_GATE waiting (account=$ACCOUNT owner_proc=${OWNER_LIVE}, acc_free=${ACC_FREE}); sleeping ${WAIT_POLL_SEC}s"
      sleep "$WAIT_POLL_SEC"
    fi
  done
  log "WAIT_GATE_PASSED starting 2-hour L4 search window on account=$ACCOUNT"
fi

SEARCH_START=$(date +%s)
SEARCH_END=$((SEARCH_START + SEARCH_WINDOW_SEC))
if [ "$CUTOFF_EPOCH" -lt "$SEARCH_END" ]; then
  SEARCH_END="$CUTOFF_EPOCH"
fi
log "SEARCH_WINDOW account=$ACCOUNT start=$SEARCH_START end=$SEARCH_END"

TRY=$((START_TRY - 1))
while true; do
  NOW=$(date +%s)
  if [ "$NOW" -ge "$SEARCH_END" ]; then
    log "STOPPED_AT_CUTOFF account=$ACCOUNT no_gpu_acquired tries=$TRY"
    rm -f "$PIDFILE"
    exit 0
  fi

  if ! pmset -g batt 2>/dev/null | grep -q "AC Power"; then
    log "WAIT: Mac on battery power; sleeping ${SPACE_SEC}s"
    sleep "$SPACE_SEC"
    continue
  fi

  # Before every request on friend's account, confirm Paper 1 hasn't restarted its runner.
  if [ "$ACCOUNT" = "fr" ] && pgrep -f "run_confidence\.py|run_e1\.py" >/dev/null 2>&1; then
    log "STOPPED_OWNER_RETURNED Paper 1 runner detected on friend account; yielding immediately"
    rm -f "$PIDFILE"
    exit 0
  fi

  ST=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" status 2>&1 || true)
  if ! printf '%s\n' "$ST" | grep -q "Active assignments: 0"; then
    if CLEAR_SESS=$(get_clear_sessions); then
      OWN_LIVE=$(find_own_e4_session "$CLEAR_SESS")
      if [ -n "$OWN_LIVE" ]; then
        log "ADOPTING_EXISTING_SESSION $OWN_LIVE (found live during busy check)"
        bootstrap_and_handoff "$OWN_LIVE"
      fi
    fi
    ONE=$(printf '%s' "$ST" | tr '\n' ' ' | cut -c1-160)
    log "WAIT: account=$ACCOUNT busy or status error ($ONE); sleeping ${SPACE_SEC}s"
    sleep "$SPACE_SEC"
    continue
  fi

  TRY=$((TRY + 1))
  SESS="${PREFIX}${TRY}"
  log "TRY_${TRY} requesting L4 account=$ACCOUNT session=$SESS"

  OUT=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" new_probe L4 "$SESS" 75 2>&1 || true)
  if printf '%s\n' "$OUT" | grep -qiE "precondition failed|too many active sessions"; then
    if CLEAR_SESS=$(get_clear_sessions); then
      OWN_LIVE=$(find_own_e4_session "$CLEAR_SESS")
      if [ -n "$OWN_LIVE" ]; then
        log "ADOPTING_EXISTING_SESSION $OWN_LIVE (found live after 412)"
        bootstrap_and_handoff "$OWN_LIVE"
      fi
    fi
    log "STOPPED_TOO_MANY_SESSIONS account=$ACCOUNT another paper holds the account; stopping retries"
    rm -f "$PIDFILE"
    exit 0
  fi

  if CLEAR_SESS=$(get_clear_sessions); then
    OWN_LIVE=$(find_own_e4_session "$CLEAR_SESS")
    if [ -n "$OWN_LIVE" ]; then
      bootstrap_and_handoff "$OWN_LIVE"
    fi
  else
    log "WARN: could not confirm sessions state after TRY_${TRY}; rechecking before next attempt"
    sleep 30
    continue
  fi

  SUMMARY=$(printf '%s\n' "$OUT" | grep -aE 'Response:|WARNING|Error|Exception' | tail -2 | tr '\n' ' ' | cut -c1-180)
  log "TRY_${TRY} no_capacity ($SUMMARY); sleeping ${SPACE_SEC}s"
  sleep "$SPACE_SEC"
done
