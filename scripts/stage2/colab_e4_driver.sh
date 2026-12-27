#!/usr/bin/env bash
# Detached Mac-side waiter + acquisition + bootstrap driver for Paper 3 Stage-2 Block E4
# (`Nemotron-Nano-9B-v2`, 1x A100 40GB or 1x L4 24GB, pre-registered copy_index=0 -> 96 paired conflict episodes).
#
# Supports BOTH Omar's account (`COLAB_ACCOUNT=ow`) and the expiring friend's account (`COLAB_ACCOUNT=fr`,
# `--auth adc` + isolated session file). Supports multi-GPU probing via `E4_GPU_ORDER` (e.g., `"A100 L4"`
# on friend's account or `"L4"` on Omar's account), with per-GPU unit caps (`E4_MAX_UNITS_A100=28`,
# `E4_MAX_UNITS_L4=8.2`) and >=330s spacing between requests of ANY GPU type.
#
# Usage:
#   COLAB_ACCOUNT=fr E4_GPU_ORDER="A100 L4" nohup bash scripts/stage2/colab_e4_driver.sh [cutoff_epoch] [max_sec] [max_units_l4] [space_sec] [start_try] </dev/null >/dev/null 2>&1 &
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export SSL_CERT_FILE=/etc/ssl/cert.pem

ACCOUNT="${COLAB_ACCOUNT:-ow}"
case "$ACCOUNT" in
  ow|fr) export COLAB_ACCOUNT="$ACCOUNT" ;;
  *) echo "unsupported COLAB_ACCOUNT='$ACCOUNT' (use ow|fr)" >&2; exit 2 ;;
esac

DEFAULT_CUTOFF=$(python3 -c "import datetime; print(int(datetime.datetime(2026,12,27,4,30,0).timestamp()))")
DEFAULT_VM_OFF=$(python3 -c "import datetime; print(int(datetime.datetime(2026,12,27,7,30,0).timestamp()))")
CUTOFF_EPOCH="${1:-$DEFAULT_CUTOFF}"
MAX_SEC="${2:-10500}"
MAX_UNITS_L4="${E4_MAX_UNITS_L4:-${3:-8.2}}"
MAX_UNITS_A100="${E4_MAX_UNITS_A100:-28}"
SPACE_SEC="${4:-330}"
START_TRY="${5:-1}"
HARD_VM_OFF_EPOCH="${E4_HARD_VM_OFF_EPOCH:-$DEFAULT_VM_OFF}"
SEARCH_WINDOW_SEC="${E4_SEARCH_WINDOW_SEC:-10800}"
WAIT_GATE="${E4_WAIT_GATE:-${E4_WAIT_FOR_P2:-1}}"
WAIT_POLL_SEC="${E4_WAIT_POLL_SEC:-300}"
GPU_ORDER="${E4_GPU_ORDER:-L4}"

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
  printf '%s\n' "$sess_list" | grep -oE "it-${ACCOUNT}-(a100|l4)-e4r[0-9]+" | head -1 || true
}

units_cap_for_session() {
  local sess="$1"
  case "$sess" in
    it-*-a100-*) printf '%s' "$MAX_UNITS_A100" ;;
    *) printf '%s' "$MAX_UNITS_L4" ;;
  esac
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
  log "ACCOUNT_VERIFIED account=$ACCOUNT gpu_order='$GPU_ORDER' balance=${bal:-?}"
}

bootstrap_and_handoff() {
  local sess="$1"
  local start_ts start_bal now_s eff_max_sec eff_max_units sup_pid remote_cmd s_try started_ok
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
  eff_max_units="$(units_cap_for_session "$sess")"

  log "ALLOCATED account=$ACCOUNT session=$sess start='$start_ts' balance=$start_bal eff_max_sec=$eff_max_sec max_units=$eff_max_units"
  printf 'account=%s\nsession=%s\nstart=%s\nbalance=%s\neff_max_sec=%s\nmax_units=%s\n' \
    "$ACCOUNT" "$sess" "$start_ts" "$start_bal" "$eff_max_sec" "$eff_max_units" > "$STATEFILE"

  # 1. Start detached HTTP-sync supervisor IMMEDIATELY (BEFORE upload & setup!) with exact per-GPU cap.
  COLAB_ACCOUNT="$ACCOUNT" nohup bash "$ROOT/scripts/stage2/colab_supervisor.sh" \
    "$sess" e4_nemo9b /content/out/e4_nemotron-nano-9b-v2 "$ROOT/results/stage2_raw/e4_nemotron-nano-9b-v2" \
    "$eff_max_sec" "$eff_max_units" 180 </dev/null >/dev/null 2>&1 &
  sup_pid=$!
  log "SUPERVISOR_LAUNCHED pid=$sup_pid account=$ACCOUNT sess=$sess max_sec=$eff_max_sec max_units=$eff_max_units"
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
  #    Batch sizes (B=5 KV-mask, B=4 strip) and 4-episode timing gate stay identical across L4 and A100.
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
    log "ERROR: failed to launch detached E4 job on $sess after 3 attempts; retrying stop until confirmed gone (keeping supervisor pid=$sup_pid alive)"
    local stop_t0 stop_now stop_el stop_att=0 stop_confirmed=0 sess_out sess_rc stop_sleep="${E4_STOP_RETRY_SEC:-30}"
    stop_t0=$(date +%s)
    while true; do
      stop_att=$((stop_att + 1))
      COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" stop "$sess" >> "$LOG" 2>&1 || true
      sess_out=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" sessions 2>/dev/null)
      sess_rc=$?
      if [ "$sess_rc" -eq 0 ] && ! printf '%s\n' "$sess_out" | grep -qF "$sess"; then
        stop_confirmed=1
        break
      fi
      stop_now=$(date +%s)
      stop_el=$((stop_now - stop_t0))
      if [ "$stop_el" -ge "$eff_max_sec" ]; then
        break
      fi
      log "WARN: start-failure stop not yet confirmed for $sess (attempt=${stop_att}, sessions_rc=${sess_rc}, elapsed=${stop_el}s/${eff_max_sec}s); retrying in ${stop_sleep}s"
      sleep "$stop_sleep"
    done
    if [ "$stop_confirmed" -eq 1 ]; then
      log "CONFIRMED_STOPPED $sess after start failure (${stop_att} attempt(s)); now stopping supervisor pid=$sup_pid"
      kill "$sup_pid" 2>/dev/null || true
    else
      log "STOP_UNCONFIRMED $sess after start failure (${stop_att} attempts / ${eff_max_sec}s); leaving supervisor pid=$sup_pid running"
    fi
  fi

  log "DRIVER_HANDOFF_COMPLETE account=$ACCOUNT sess=$sess sup_pid=$sup_pid"
  rm -f "$PIDFILE"
  exit 0
}

log "DRIVER_STARTED pid=$$ account=$ACCOUNT gpu_order='$GPU_ORDER' cutoff_epoch=$CUTOFF_EPOCH hard_vm_off=$HARD_VM_OFF_EPOCH max_sec=$MAX_SEC max_units_l4=$MAX_UNITS_L4 max_units_a100=$MAX_UNITS_A100 space_sec=$SPACE_SEC start_try=$START_TRY wait_gate=$WAIT_GATE"
verify_account_balance_guard

# Phase 0: Optional wait gate (both priority owner absent & Active assignments: 0 on 2 checks 5m apart).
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
  log "WAIT_GATE_PASSED starting L4/A100 search window on account=$ACCOUNT"
fi

SEARCH_START=$(date +%s)
SEARCH_END=$((SEARCH_START + SEARCH_WINDOW_SEC))
if [ "$CUTOFF_EPOCH" -lt "$SEARCH_END" ]; then
  SEARCH_END="$CUTOFF_EPOCH"
fi
log "SEARCH_WINDOW account=$ACCOUNT start=$SEARCH_START end=$SEARCH_END gpu_order='$GPU_ORDER'"

if [ "${E4_INITIAL_DELAY_SEC:-0}" -gt 0 ]; then
  log "INITIAL_DELAY sleeping ${E4_INITIAL_DELAY_SEC}s to preserve >=330s spacing from prior driver"
  sleep "${E4_INITIAL_DELAY_SEC}"
fi

# Parse GPU_ORDER into array for clean round-robin probing (>=330s between requests of ANY type).
read -r -a GPU_ARR <<< "$GPU_ORDER"
N_GPUS=${#GPU_ARR[@]}

TRY=$((START_TRY - 1))
IDX=0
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

  # Before every request, confirm the priority owner hasn't returned (Paper 1 on fr, Paper 2 on ow).
  if [ "$ACCOUNT" = "fr" ] && pgrep -f "run_confidence\.py|run_e1\.py" >/dev/null 2>&1; then
    log "STOPPED_OWNER_RETURNED Paper 1 runner detected on friend account; yielding immediately"
    rm -f "$PIDFILE"
    exit 0
  elif [ "$ACCOUNT" = "ow" ] && pgrep -f "authority\.colab\.driver" >/dev/null 2>&1; then
    log "STOPPED_OWNER_RETURNED Paper 2 driver detected on Omar account; yielding immediately"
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

  GPU="${GPU_ARR[$((IDX % N_GPUS))]}"
  IDX=$((IDX + 1))
  GPU_TAG=$(printf '%s' "$GPU" | tr 'A-Z' 'a-z')
  TRY=$((TRY + 1))
  SESS="it-${ACCOUNT}-${GPU_TAG}-e4r${TRY}"
  log "TRY_${TRY} requesting ${GPU} account=$ACCOUNT session=$SESS"

  OUT=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" new_probe "$GPU" "$SESS" 75 2>&1 || true)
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
  log "TRY_${TRY} no_capacity gpu=${GPU} ($SUMMARY); sleeping ${SPACE_SEC}s"
  sleep "$SPACE_SEC"
done
