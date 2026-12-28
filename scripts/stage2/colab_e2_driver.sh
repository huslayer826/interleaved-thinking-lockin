#!/usr/bin/env bash
# Detached Mac-side acquisition + bootstrap driver for Paper 3 Stage-2 Block E2
# (fresh Crossover-v2, 5-turn & 7-turn, 100% resumable via `Stage2Cache` `cache.jsonl`).
#
# Reuses hardened `colab_s2.sh` + `colab_supervisor.sh` (HTTP `ls`/`download` sync, per-GPU caps,
# 3-streak `sessions` guard, A100+L4 adopt/stop, Paper-1 yield guard, separate-dir/tag dev smoke gate
# at 75% with tail-40 error dump, multi-session stop-on-error + total cap enforcement, and per-session
# GPU disclosure ledger `session_history.jsonl`).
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
SMOKE_MIN_SUBMITTED_PP="${E2_SMOKE_MIN_SUBMITTED_PP:-75.0}"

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
SUP_POLL_SEC="${E2_SUP_POLL_SEC:-180}"
SUP_WAIT_POLL_SEC="${E2_SUP_WAIT_POLL_SEC:-30}"
STOP_RETRY_SLEEP_SEC="${E2_STOP_RETRY_SEC:-30}"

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
setup_retries = 0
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
            if r.get("outcome") == "RETRY_SETUP_NETWORK":
                setup_retries += 1
print(f"{n_sess} {total_u:.3f} {setup_retries}")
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

classify_session_outcome() {
  local sup_log="$1"
  local job_log="$2"
  local setup_retries="$3"
  python3 - "$sup_log" "$job_log" "$setup_retries" <<'PY'
import re, sys
from pathlib import Path

sup_p, job_p, retries = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
sup_txt = sup_p.read_text(encoding="utf-8", errors="replace") if sup_p.exists() else ""
job_txt = job_p.read_text(encoding="utf-8", errors="replace") if job_p.exists() else ""

# Inspect the final terminal supervisor decision.
stop_reasons = re.findall(r"STOPPING [^\n]+ \(reason: (.+?)\)\s+—", sup_txt)
if not stop_reasons:
    stop_reasons = re.findall(r"STOPPING [^\n]+ \(reason: ([^)]+)\)", sup_txt)
if "SESSION_GONE " in sup_txt and not stop_reasons:
    print("CONTINUE session_gone")
    raise SystemExit(0)

if not stop_reasons:
    print("STOP_ERROR supervisor_ended_without_reason")
    raise SystemExit(0)

reason = stop_reasons[-1].strip()
if any(k in reason for k in ("max_seconds_reached", "max_units_reached", "mac_battery_low", "battery_low")):
    print(f"CONTINUE {reason}")
    raise SystemExit(0)

if "remote_job_exited" in reason or "EXIT" in reason:
    exits = re.findall(r"(?:^|\s)EXIT\s+([0-9]+)", job_txt)
    if not exits:
        exits = re.findall(r"EXIT\s+([0-9]+)", reason)
    if not exits:
        print("STOP_ERROR remote_job_exited_no_code")
        raise SystemExit(0)
    code = int(exits[-1])
    if code == 0:
        print("STOP_ERROR exit_0_missing_outputs")
        raise SystemExit(0)
    # Allow at most 1 retry if setup failed before SETUP_OK due to a transient download/network error.
    net_pat = re.compile(
        r"ConnectionError|ReadTimeout|HTTPError|timed out|Temporary failure|Could not resolve|"
        r"Connection reset|Failed to download|Connection was lost|502|503|504",
        re.IGNORECASE,
    )
    if "SETUP_OK" not in job_txt and net_pat.search(job_txt) and retries < 1:
        print(f"RETRY_SETUP_NETWORK exit_{code}_transient_setup_error")
        raise SystemExit(0)
    print(f"STOP_ERROR nonzero_exit_{code}")
    raise SystemExit(0)

print(f"STOP_ERROR unknown_reason:{reason[:80]}")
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
  local gpu_type start_ts start_bal now_s eff_max_sec sess_cap rem_total eff_max_units
  local sup_log sup_pidfile sup_pid smoke_prefix remote_cmd s_try started_ok
  local n_sess used_u setup_retries next_sess_num end_bal used_this outcome_line outcome_kind outcome_detail
  read -r n_sess used_u setup_retries <<< "$(ledger_stats)"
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
    eff_max_sec="${E2_MIN_EFF_SEC:-60}"
  fi
  [ "$eff_max_sec" -lt "${E2_MIN_EFF_SEC:-60}" ] && eff_max_sec="${E2_MIN_EFF_SEC:-60}"

  sess_cap="$(units_cap_for_session "$sess")"
  rem_total=$(python3 -c "print(f'{max(0.5, float($MAX_TOTAL_UNITS) - float($used_u)):.2f}')")
  eff_max_units=$(python3 -c "print(f'{min(float($sess_cap), float($rem_total)):.2f}')")

  sup_log="${SUPERVISOR_LOG:-${SUPERVISOR_LOG_DIR:-$ROOT/.aris/local}/supervisor_${sess}.log}"
  sup_pidfile="${SUPERVISOR_PIDFILE:-${SUPERVISOR_LOG_DIR:-$ROOT/.aris/local}/supervisor_${sess}.pid}"

  log "ALLOCATED account=$ACCOUNT session=$sess gpu_type=$gpu_type session_num=${next_sess_num}/${MAX_SESSIONS} start='$start_ts' balance=$start_bal eff_max_sec=$eff_max_sec max_units=$eff_max_units (used_so_far=${used_u}/${MAX_TOTAL_UNITS})"
  printf 'account=%s\nsession=%s\ngpu_type=%s\nmodel=%s\nhorizon=%s\nsession_num=%s\nstart=%s\nbalance=%s\neff_max_sec=%s\nmax_units=%s\nsup_log=%s\n' \
    "$ACCOUNT" "$sess" "$gpu_type" "$MODEL" "$HORIZON" "$next_sess_num" "$start_ts" "$start_bal" "$eff_max_sec" "$eff_max_units" "$sup_log" > "$STATEFILE"
  append_ledger event=start account="$ACCOUNT" session="$sess" gpu_type="$gpu_type" model="$MODEL" horizon="$HORIZON" \
    session_num="$next_sess_num" start_bal="$start_bal" eff_max_sec="$eff_max_sec" max_units="$eff_max_units"

  # 1. Start detached HTTP-sync supervisor IMMEDIATELY (BEFORE upload & setup!) with exact per-GPU cap.
  COLAB_ACCOUNT="$ACCOUNT" SUPERVISOR_LOG="$sup_log" SUPERVISOR_PIDFILE="$sup_pidfile" \
    nohup bash "$ROOT/scripts/stage2/colab_supervisor.sh" \
    "$sess" "$RUN_TAG" "$REMOTE_OUT" "$LOCAL_OUT" \
    "$eff_max_sec" "$eff_max_units" "$SUP_POLL_SEC" </dev/null >/dev/null 2>&1 &
  sup_pid=$!
  log "SUPERVISOR_LAUNCHED pid=$sup_pid account=$ACCOUNT sess=$sess gpu_type=$gpu_type max_sec=$eff_max_sec max_units=$eff_max_units sup_log=$sup_log"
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
  #    - Optional fast dev smoke check (1 ticket/domain x keep/strip x visible/notes = 64 eps,
  #      min_submitted_pp=75.0) in its OWN output folder & tag (`${REMOTE_SMOKE_OUT}`, `${SMOKE_TAG}`)
  #      so supervisor never downloads smoke `episodes.jsonl.gz` into `${LOCAL_OUT}`; if smoke fails,
  #      prints the last 40 lines of the smoke log into the main job log before exiting with its rc!
  #    - Full E2 test run with `--cache-chunk 256` into `${REMOTE_OUT}`.
  smoke_prefix=""
  if [ "$RUN_SMOKE" = "1" ] && [ ! -s "$LOCAL_OUT/cache.jsonl" ]; then
    smoke_prefix="(mkdir -p ${REMOTE_SMOKE_OUT} && /content/venv/bin/python scripts/stage2/run_e2_crossover_v2.py --model ${MODEL} --split dev --horizon ${HORIZON} --copies 1 --limit 1 --policies keep strip --results visible notes --max-model-len ${MAX_MODEL_LEN} --gpu-mem ${GPU_MEM} --cache-chunk ${CACHE_CHUNK} --min-submitted-pp ${SMOKE_MIN_SUBMITTED_PP} --out ${REMOTE_SMOKE_OUT} > ${REMOTE_SMOKE_OUT}/${SMOKE_TAG}.log 2>&1 || { rc=\$?; echo \"=== E2 SMOKE FAILED (rc=\$rc) tail -n 40 ===\"; tail -n 40 ${REMOTE_SMOKE_OUT}/${SMOKE_TAG}.log 2>&1 || true; exit \$rc; }) && "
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
    log "ERROR: failed to launch detached E2 job on $sess after 3 attempts; retrying stop until confirmed gone (keeping supervisor pid=$sup_pid alive)"
    local stop_t0 stop_now stop_el stop_att=0 stop_confirmed=0 sess_out sess_rc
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
      log "WARN: start-failure stop not yet confirmed for $sess (attempt=${stop_att}, sessions_rc=${sess_rc}, elapsed=${stop_el}s/${eff_max_sec}s); retrying in ${STOP_RETRY_SLEEP_SEC}s"
      sleep "$STOP_RETRY_SLEEP_SEC"
    done
    if [ "$stop_confirmed" -eq 1 ]; then
      log "CONFIRMED_STOPPED $sess after start failure (${stop_att} attempt(s)); now stopping supervisor pid=$sup_pid"
      kill "$sup_pid" 2>/dev/null || true
    else
      log "STOP_UNCONFIRMED $sess after start failure (${stop_att} attempts / ${eff_max_sec}s); leaving supervisor pid=$sup_pid running"
    fi
    end_bal=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" balance 2>/dev/null || echo "?")
    used_this=$(python3 - "$start_bal" "$end_bal" "$eff_max_units" <<'PY'
import sys
s_bal, e_bal, cap = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    print(f"{max(0.0, float(s_bal) - float(e_bal)):.3f}")
except Exception:
    print(f"{float(cap):.3f}")
PY
)
    append_ledger event=end account="$ACCOUNT" session="$sess" gpu_type="$gpu_type" session_num="$next_sess_num" \
      start_bal="$start_bal" end_bal="$end_bal" units_used="$used_this" outcome="STOP_ERROR" detail="start_failed_3x"
    rm -f "$PIDFILE"
    exit 1
  fi

  if [ "$MULTI_SESSION" != "1" ]; then
    log "DRIVER_HANDOFF_COMPLETE account=$ACCOUNT sess=$sess gpu_type=$gpu_type sup_pid=$sup_pid"
    rm -f "$PIDFILE"
    exit 0
  fi

  # Multi-session mode: wait for supervisor PID to finish, charge full cap if end_bal is unreadable,
  # and ONLY continue automatically on cap/gone (or at most 1 transient network setup retry).
  log "WAITING_FOR_SUPERVISOR pid=$sup_pid sess=$sess"
  while kill -0 "$sup_pid" 2>/dev/null; do
    sleep "$SUP_WAIT_POLL_SEC"
  done
  end_bal=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" balance 2>/dev/null || echo "?")
  used_this=$(python3 - "$start_bal" "$end_bal" "$eff_max_units" <<'PY'
import sys
s_bal, e_bal, cap = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    print(f"{max(0.0, float(s_bal) - float(e_bal)):.3f}")
except Exception:
    print(f"{float(cap):.3f}")
PY
)
  if e2_is_complete; then
    append_ledger event=end account="$ACCOUNT" session="$sess" gpu_type="$gpu_type" session_num="$next_sess_num" \
      start_bal="$start_bal" end_bal="$end_bal" units_used="$used_this" outcome="COMPLETE" detail="outputs_present"
    log "E2_COMPLETE model=$MODEL horizon=$HORIZON sess=$sess gpu_type=$gpu_type units_used=$used_this local_out=$LOCAL_OUT"
    rm -f "$PIDFILE"
    exit 0
  fi

  outcome_line=$(classify_session_outcome "$sup_log" "$LOCAL_OUT/${RUN_TAG}.log" "$setup_retries")
  outcome_kind="${outcome_line%% *}"
  outcome_detail="${outcome_line#* }"
  append_ledger event=end account="$ACCOUNT" session="$sess" gpu_type="$gpu_type" session_num="$next_sess_num" \
    start_bal="$start_bal" end_bal="$end_bal" units_used="$used_this" outcome="$outcome_kind" detail="$outcome_detail"
  log "SESSION_ENDED sess=$sess gpu_type=$gpu_type start_bal=$start_bal end_bal=$end_bal units_used=$used_this outcome=$outcome_kind detail=$outcome_detail"

  if [ "$outcome_kind" = "CONTINUE" ] || [ "$outcome_kind" = "RETRY_SETUP_NETWORK" ]; then
    return 0
  fi

  log "STOPPED_ON_SESSION_ERROR sess=$sess outcome=$outcome_kind detail=$outcome_detail (not repeating failed run)"
  rm -f "$PIDFILE"
  exit 1
}

log "DRIVER_STARTED pid=$$ account=$ACCOUNT model=$MODEL horizon=$HORIZON gpu_order='$GPU_ORDER' cutoff_epoch=$CUTOFF_EPOCH hard_vm_off=$HARD_VM_OFF_EPOCH max_sec=$MAX_SEC max_units_l4=$MAX_UNITS_L4 max_units_a100=$MAX_UNITS_A100 max_sessions=$MAX_SESSIONS max_total_units=$MAX_TOTAL_UNITS space_sec=$SPACE_SEC start_try=$START_TRY smoke_min_pp=$SMOKE_MIN_SUBMITTED_PP wait_for_e4=$WAIT_FOR_E4 multi_session=$MULTI_SESSION"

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

  read -r N_SESS USED_U _ <<< "$(ledger_stats)"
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
