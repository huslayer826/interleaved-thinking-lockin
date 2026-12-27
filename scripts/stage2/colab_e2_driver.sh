#!/usr/bin/env bash
# Detached Mac-side acquisition + bootstrap driver for Paper 3 Stage-2 Block E2
# (fresh Crossover-v2, 5-turn & 7-turn, 100% resumable via `Stage2Cache` `cache.jsonl`).
#
# Reuses hardened `colab_s2.sh` + `colab_supervisor.sh` (HTTP `ls`/`download` sync, per-GPU caps,
# 3-streak `sessions` guard, A100+L4 adopt/stop, Paper-1 yield guard, separate-dir/tag dev smoke gate,
# multi-session total cap enforcement, and per-session GPU disclosure ledger `session_history.jsonl`).
#
# Usage:
#   COLAB_ACCOUNT=fr E2_GPU_ORDER="A100 L4" E2_MODEL=gpt-oss-20b E2_HORIZON=extended_7turn \
#     nohup bash scripts/stage2/colab_e2_driver.sh [cutoff_epoch] [max_sec] [max_units_l4] [space_sec] [start_try] </dev/null >/dev/null 2>&1 &
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export SSL_CERT_FILE=/etc/ssl/cert.pem

ACCOUNT="${COLAB_ACCOUNT:-fr}"
case "$ACCOUNT" in
  ow|fr) export COLAB_ACCOUNT="$ACCOUNT" ;;
  *) echo "unsupported COLAB_ACCOUNT='$ACCOUNT' (use ow|fr)" >&2; exit 2 ;;
esac

MODEL="${E2_MODEL:-gpt-oss-20b}"
HORIZON="${E2_HORIZON:-extended_7turn}"
SPLIT="${E2_SPLIT:-test}"
POLICIES="${E2_POLICIES:-keep strip last1 keep_remind}"
RESULTS="${E2_RESULTS:-visible notes removed}"
MAX_MODEL_LEN="${E2_MAX_MODEL_LEN:-16384}"
GPU_MEM="${E2_GPU_MEM:-0.90}"
CACHE_CHUNK="${E2_CACHE_CHUNK:-256}"
RUN_SMOKE="${E2_RUN_SMOKE:-1}"

DEFAULT_CUTOFF=$(python3 -c "import datetime; print(int(datetime.datetime(2026,12,27,14,0,0).timestamp()))")
DEFAULT_VM_OFF=$(python3 -c "import datetime; print(int(datetime.datetime(2026,12,27,17,0,0).timestamp()))")
CUTOFF_EPOCH="${1:-$DEFAULT_CUTOFF}"
MAX_SEC="${2:-10500}"
MAX_UNITS_L4="${E2_MAX_UNITS_L4:-${3:-8.2}}"
MAX_UNITS_A100="${E2_MAX_UNITS_A100:-28}"
MAX_SESSIONS="${E2_MAX_SESSIONS:-3}"
MAX_TOTAL_UNITS="${E2_MAX_TOTAL_UNITS:-36}"
SPACE_SEC="${4:-330}"
START_TRY="${5:-1}"
HARD_VM_OFF_EPOCH="${E2_HARD_VM_OFF_EPOCH:-$DEFAULT_VM_OFF}"
GPU_ORDER="${E2_GPU_ORDER:-A100 L4}"
WAIT_FOR_E4="${E2_WAIT_FOR_E4:-0}"
WAIT_POLL_SEC="${E2_WAIT_POLL_SEC:-120}"
MULTI_SESSION="${E2_MULTI_SESSION:-0}"

RUN_TAG="e2_${MODEL}_${HORIZON}"
SMOKE_TAG="${RUN_TAG}_smoke"
LOCAL_OUT="${E2_LOCAL_OUT:-$ROOT/results/stage2_raw/${RUN_TAG}}"
REMOTE_OUT="/content/out/${RUN_TAG}"
REMOTE_SMOKE_OUT="/content/out/${SMOKE_TAG}"

mkdir -p "$ROOT/.aris/local" "$LOCAL_OUT"
LOG="${E2_DRIVER_LOG:-$ROOT/.aris/local/${RUN_TAG}_driver_${ACCOUNT}.log}"
PIDFILE="${E2_DRIVER_PIDFILE:-$ROOT/.aris/local/${RUN_TAG}_driver_${ACCOUNT}.pid}"
STATEFILE="${E2_STATEFILE:-$ROOT/.aris/local/${RUN_TAG}_active_session_${ACCOUNT}.txt}"
HISTORY_FILE="$LOCAL_OUT/session_history.jsonl"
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

find_own_e2_session() {
  local sess_list="$1"
  printf '%s\n' "$sess_list" | grep -oE "it-${ACCOUNT}-(a100|l4)-e2r[0-9]+" | head -1 || true
}

gpu_type_for_session() {
  local sess="$1"
  case "$sess" in
    it-*-a100-*) printf 'A100-40GB' ;;
    it-*-l4-*) printf 'L4-24GB' ;;
    *) printf 'UNKNOWN' ;;
  esac
}

units_cap_for_session() {
  local sess="$1"
  case "$sess" in
    it-*-a100-*) printf '%s' "$MAX_UNITS_A100" ;;
    *) printf '%s' "$MAX_UNITS_L4" ;;
  esac
}

ledger_stats() {
  python3 - "$HISTORY_FILE" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
n_sess = 0
total_u = 0.0
if p.exists():
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("event") == "start":
            n_sess += 1
        elif r.get("event") == "end":
            total_u += float(r.get("units_used", 0.0) or 0.0)
print(f"{n_sess} {total_u:.3f}")
PY
}

append_ledger() {
  python3 - "$HISTORY_FILE" "$@" <<'PY'
import json, sys, time
from pathlib import Path
p = Path(sys.argv[1])
rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
for kv in sys.argv[2:]:
    if "=" in kv:
        k, v = kv.split("=", 1)
        if k in ("eff_max_sec", "session_num"):
            try:
                v = int(v)
            except Exception:
                pass
        elif k in ("max_units", "units_used", "start_bal", "end_bal"):
            try:
                v = float(v)
            except Exception:
                pass
        rec[k] = v
with p.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
PY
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
  log "ACCOUNT_VERIFIED account=$ACCOUNT model=$MODEL horizon=$HORIZON gpu_order='$GPU_ORDER' balance=${bal:-?}"
}

e2_is_complete() {
  [ -s "$LOCAL_OUT/e2_summary.json" ] && [ -s "$LOCAL_OUT/episodes.jsonl.gz" ]
}

bootstrap_and_run_session() {
  local sess="$1"
  local gpu_type start_ts start_bal now_s eff_max_sec sess_cap rem_total eff_max_units sup_pid smoke_prefix remote_cmd s_try started_ok
  local n_sess used_u next_sess_num end_bal used_this
  read -r n_sess used_u <<< "$(ledger_stats)"
  next_sess_num=$((n_sess + 1))

  gpu_type="$(gpu_type_for_session "$sess")"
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

  sess_cap="$(units_cap_for_session "$sess")"
  rem_total=$(python3 -c "print(f'{max(0.5, float($MAX_TOTAL_UNITS) - float($used_u)):.2f}')")
  eff_max_units=$(python3 -c "print(f'{min(float($sess_cap), float($rem_total)):.2f}')")

  log "ALLOCATED account=$ACCOUNT session=$sess gpu_type=$gpu_type session_num=${next_sess_num}/${MAX_SESSIONS} start='$start_ts' balance=$start_bal eff_max_sec=$eff_max_sec max_units=$eff_max_units (used_so_far=${used_u}/${MAX_TOTAL_UNITS})"
  printf 'account=%s\nsession=%s\ngpu_type=%s\nmodel=%s\nhorizon=%s\nsession_num=%s\nstart=%s\nbalance=%s\neff_max_sec=%s\nmax_units=%s\n' \
    "$ACCOUNT" "$sess" "$gpu_type" "$MODEL" "$HORIZON" "$next_sess_num" "$start_ts" "$start_bal" "$eff_max_sec" "$eff_max_units" > "$STATEFILE"
  append_ledger event=start account="$ACCOUNT" session="$sess" gpu_type="$gpu_type" model="$MODEL" horizon="$HORIZON" \
    session_num="$next_sess_num" start_bal="$start_bal" eff_max_sec="$eff_max_sec" max_units="$eff_max_units"

  # 1. Start detached HTTP-sync supervisor IMMEDIATELY (BEFORE upload & setup!) with exact per-GPU cap.
  COLAB_ACCOUNT="$ACCOUNT" nohup bash "$ROOT/scripts/stage2/colab_supervisor.sh" \
    "$sess" "$RUN_TAG" "$REMOTE_OUT" "$LOCAL_OUT" \
    "$eff_max_sec" "$eff_max_units" 180 </dev/null >/dev/null 2>&1 &
  sup_pid=$!
  log "SUPERVISOR_LAUNCHED pid=$sup_pid account=$ACCOUNT sess=$sess gpu_type=$gpu_type max_sec=$eff_max_sec max_units=$eff_max_units"
  printf 'supervisor_pid=%s\n' "$sup_pid" >> "$STATEFILE"

  # 2. Push lightweight repo code archive.
  log "PUSHING code to $sess"
  if ! COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" push "$sess" >> "$LOG" 2>&1; then
    log "WARN: push failed once, retrying"
    sleep 5
    COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" push "$sess" >> "$LOG" 2>&1 || true
  fi

  # 3. Upload saved `cache.jsonl` for 100% lossless resume across sessions.
  if [ -s "$LOCAL_OUT/cache.jsonl" ]; then
    log "UPLOADING resume file cache.jsonl ($(wc -l < "$LOCAL_OUT/cache.jsonl" | tr -d ' ') rows)"
    COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" pushfile "$sess" \
      "$LOCAL_OUT/cache.jsonl" "$REMOTE_OUT/cache.jsonl" >> "$LOG" 2>&1 || true
  fi

  # 4. Build one detached VM command:
  #    - Setup venv
  #    - Optional fast dev smoke check (1 ticket/domain x 2 policies x 2 results = 64 eps, ~1-2 min)
  #      in its OWN output folder & tag (`${REMOTE_SMOKE_OUT}`, `${SMOKE_TAG}`) so supervisor never
  #      downloads smoke `episodes.jsonl.gz` into `${LOCAL_OUT}`!
  #    - Full E2 test run with `--cache-chunk 256` into `${REMOTE_OUT}`.
  smoke_prefix=""
  if [ "$RUN_SMOKE" = "1" ] && [ ! -s "$LOCAL_OUT/cache.jsonl" ]; then
    smoke_prefix="mkdir -p ${REMOTE_SMOKE_OUT} && /content/venv/bin/python scripts/stage2/run_e2_crossover_v2.py --model ${MODEL} --split dev --horizon ${HORIZON} --copies 1 --limit 1 --policies keep strip --results visible notes --max-model-len ${MAX_MODEL_LEN} --gpu-mem ${GPU_MEM} --cache-chunk ${CACHE_CHUNK} --min-submitted-pp 90.0 --out ${REMOTE_SMOKE_OUT} > ${REMOTE_SMOKE_OUT}/${SMOKE_TAG}.log 2>&1 && "
  fi
  remote_cmd="bash scripts/colab_setup.sh && ${smoke_prefix}/content/venv/bin/python scripts/stage2/run_e2_crossover_v2.py --model ${MODEL} --split ${SPLIT} --horizon ${HORIZON} --policies ${POLICIES} --results ${RESULTS} --max-model-len ${MAX_MODEL_LEN} --gpu-mem ${GPU_MEM} --cache-chunk ${CACHE_CHUNK} --out ${REMOTE_OUT}"

  log "STARTING detached setup + run_e2_crossover_v2.py on $sess"
  started_ok=0
  for s_try in 1 2 3; do
    if COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" start "$sess" "$RUN_TAG" "$remote_cmd" >> "$LOG" 2>&1; then
      started_ok=1
      break
    fi
    log "WARN: start attempt $s_try failed on $sess; retrying in 5s"
    sleep 5
  done
  if [ "$started_ok" -ne 1 ]; then
    log "ERROR: failed to launch detached E2 job on $sess after 3 attempts; stopping VM cleanly"
    COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" stop "$sess" >> "$LOG" 2>&1 || true
  fi

  if [ "$MULTI_SESSION" != "1" ]; then
    log "DRIVER_HANDOFF_COMPLETE account=$ACCOUNT sess=$sess gpu_type=$gpu_type sup_pid=$sup_pid"
    rm -f "$PIDFILE"
    exit 0
  fi

  # Multi-session mode: wait for supervisor PID to finish and record units used before deciding whether to resume.
  log "WAITING_FOR_SUPERVISOR pid=$sup_pid sess=$sess"
  while kill -0 "$sup_pid" 2>/dev/null; do
    sleep 30
  done
  end_bal=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" balance 2>/dev/null || echo "?")
  used_this=$(python3 -c "
try:
    print(f'{max(0.0, float(\"$start_bal\") - float(\"$end_bal\")):.3f}')
except Exception:
    print('0.000')
")
  append_ledger event=end account="$ACCOUNT" session="$sess" gpu_type="$gpu_type" session_num="$next_sess_num" \
    start_bal="$start_bal" end_bal="$end_bal" units_used="$used_this"
  log "SESSION_ENDED sess=$sess gpu_type=$gpu_type start_bal=$start_bal end_bal=$end_bal units_used=$used_this"
  if e2_is_complete; then
    log "E2_COMPLETE model=$MODEL horizon=$HORIZON local_out=$LOCAL_OUT"
    rm -f "$PIDFILE"
    exit 0
  fi
}

log "DRIVER_STARTED pid=$$ account=$ACCOUNT model=$MODEL horizon=$HORIZON gpu_order='$GPU_ORDER' cutoff_epoch=$CUTOFF_EPOCH hard_vm_off=$HARD_VM_OFF_EPOCH max_sec=$MAX_SEC max_units_l4=$MAX_UNITS_L4 max_units_a100=$MAX_UNITS_A100 max_sessions=$MAX_SESSIONS max_total_units=$MAX_TOTAL_UNITS space_sec=$SPACE_SEC start_try=$START_TRY wait_for_e4=$WAIT_FOR_E4 multi_session=$MULTI_SESSION"

if [ "$WAIT_FOR_E4" = "1" ]; then
  log "WAIT_FOR_E4 enabled: waiting until E4 driver and supervisor are both gone (making zero colab calls while waiting)"
  while true; do
    NOW=$(date +%s)
    if [ "$NOW" -ge "$CUTOFF_EPOCH" ]; then
      log "STOPPED_AT_CUTOFF while waiting for E4 to end"
      rm -f "$PIDFILE"
      exit 0
    fi
    E4_ALIVE=0
    if pgrep -f "colab_e4_driver\.sh" >/dev/null 2>&1 || pgrep -f "colab_supervisor\.sh.*e4r" >/dev/null 2>&1; then
      E4_ALIVE=1
    fi
    if [ "$E4_ALIVE" -eq 0 ]; then
      log "E4_ENDED waiting ${SPACE_SEC}s spacing buffer before first E2 check"
      sleep "$SPACE_SEC"
      break
    fi
    sleep "$WAIT_POLL_SEC"
  done
fi

verify_account_balance_guard

if [ "${E2_INITIAL_DELAY_SEC:-0}" -gt 0 ]; then
  log "INITIAL_DELAY sleeping ${E2_INITIAL_DELAY_SEC}s to preserve >=330s spacing"
  sleep "${E2_INITIAL_DELAY_SEC}"
fi

read -r -a GPU_ARR <<< "$GPU_ORDER"
N_GPUS=${#GPU_ARR[@]}

TRY=$((START_TRY - 1))
IDX=0
while true; do
  if e2_is_complete; then
    log "E2_ALREADY_COMPLETE local_out=$LOCAL_OUT"
    rm -f "$PIDFILE"
    exit 0
  fi

  read -r N_SESS USED_U <<< "$(ledger_stats)"
  if [ "$N_SESS" -ge "$MAX_SESSIONS" ]; then
    log "STOPPED_MAX_SESSIONS used=${N_SESS}/${MAX_SESSIONS} total_units=${USED_U}/${MAX_TOTAL_UNITS}"
    rm -f "$PIDFILE"
    exit 0
  fi
  BUDGET_OK=$(python3 -c "print(1 if float($USED_U) < float($MAX_TOTAL_UNITS) - 0.5 else 0)")
  if [ "$BUDGET_OK" != "1" ]; then
    log "STOPPED_MAX_TOTAL_UNITS used=${USED_U}/${MAX_TOTAL_UNITS} sessions=${N_SESS}/${MAX_SESSIONS}"
    rm -f "$PIDFILE"
    exit 0
  fi

  NOW=$(date +%s)
  if [ "$NOW" -ge "$CUTOFF_EPOCH" ]; then
    log "STOPPED_AT_CUTOFF account=$ACCOUNT tries=$TRY sessions=${N_SESS}/${MAX_SESSIONS} total_units=${USED_U}/${MAX_TOTAL_UNITS}"
    rm -f "$PIDFILE"
    exit 0
  fi

  if ! pmset -g batt 2>/dev/null | grep -q "AC Power"; then
    log "WAIT: Mac on battery power; sleeping ${SPACE_SEC}s"
    sleep "$SPACE_SEC"
    continue
  fi

  if [ "$ACCOUNT" = "fr" ] && pgrep -f "run_confidence\.py|run_e1\.py" >/dev/null 2>&1; then
    log "STOPPED_OWNER_RETURNED Paper 1 runner detected on friend account; yielding immediately"
    rm -f "$PIDFILE"
    exit 0
  fi

  ST=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" status 2>&1 || true)
  if ! printf '%s\n' "$ST" | grep -q "Active assignments: 0"; then
    if CLEAR_SESS=$(get_clear_sessions); then
      OWN_LIVE=$(find_own_e2_session "$CLEAR_SESS")
      if [ -n "$OWN_LIVE" ]; then
        log "ADOPTING_EXISTING_SESSION $OWN_LIVE (found live during busy check)"
        bootstrap_and_run_session "$OWN_LIVE"
        sleep "$SPACE_SEC"
        continue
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
  SESS="it-${ACCOUNT}-${GPU_TAG}-e2r${TRY}"
  log "TRY_${TRY} requesting ${GPU} account=$ACCOUNT session=$SESS"

  OUT=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" new_probe "$GPU" "$SESS" 75 2>&1 || true)
  if printf '%s\n' "$OUT" | grep -qiE "precondition failed|too many active sessions"; then
    if CLEAR_SESS=$(get_clear_sessions); then
      OWN_LIVE=$(find_own_e2_session "$CLEAR_SESS")
      if [ -n "$OWN_LIVE" ]; then
        log "ADOPTING_EXISTING_SESSION $OWN_LIVE (found live after 412)"
        bootstrap_and_run_session "$OWN_LIVE"
        sleep "$SPACE_SEC"
        continue
      fi
    fi
    log "STOPPED_TOO_MANY_SESSIONS account=$ACCOUNT another paper holds the account; stopping retries"
    rm -f "$PIDFILE"
    exit 0
  fi

  if CLEAR_SESS=$(get_clear_sessions); then
    OWN_LIVE=$(find_own_e2_session "$CLEAR_SESS")
    if [ -n "$OWN_LIVE" ]; then
      bootstrap_and_run_session "$OWN_LIVE"
      sleep "$SPACE_SEC"
      continue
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
