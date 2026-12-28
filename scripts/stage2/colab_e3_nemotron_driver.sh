#!/usr/bin/env bash
# Detached Mac-side multi-session acquisition + bootstrap driver for Paper 3 Stage-2 Block E3
# on `Nemotron-Nano-9B-v2` (hybrid Mamba-2/Transformer, Omar's Colab account, L4 only).
#
# Guarantees:
#   - Strictly `COLAB_ACCOUNT=ow`, L4 only (`it-ow-l4-e3nr<N>`), up to 3 sequential sessions
#     (10,500s & 8.2 units each, 24.6 units total, >=330s spacing).
#   - Checks Paper 2 (`authority.colab.driver`) before starting (2-check wait gate) AND before
#     every GPU request; yields immediately if Paper 2 appears.
#   - Immediately launches detached `colab_supervisor.sh` BEFORE upload/setup so caps track full VM life.
#   - Uploads ONLY `cache.jsonl` on resume (never `.jsonl.gz` files) so `run_e3_live.py` replays finished
#     studies from cache in <1s and writes complete metrics into `e3_summary.json`.
#   - Uses `--gpu-mem 0.95`, `--cache-chunk 64` (per-chunk calls/s + tok/s logging), no `--effort`,
#     and Nemotron's own Stage-1 `results/crossover/test_nemotron-nano-9b-v2/episodes.jsonl.gz`.
#   - Multi-session stop-on-error: continues ONLY on time/unit/battery cap or SESSION_GONE (or at most
#     1 transient pre-SETUP_OK network retry); stops immediately on non-zero EXIT.
#   - Full-cap unit charge on unreadable end balance, adopt-on-timeout/busy/412, and confirmed stop on
#     start failure.
#
# Usage:
#   COLAB_ACCOUNT=ow E3N_HARD_VM_OFF_EPOCH=1798480800 \
#     nohup bash scripts/stage2/colab_e3_nemotron_driver.sh [cutoff_epoch] [max_sec] [max_units] [space_sec] [start_try] </dev/null >/dev/null 2>&1 &
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export SSL_CERT_FILE=/etc/ssl/cert.pem

ACCOUNT="${COLAB_ACCOUNT:-ow}"
if [ "$ACCOUNT" != "ow" ]; then
  echo "colab_e3_nemotron_driver.sh is scoped to COLAB_ACCOUNT=ow (got '$ACCOUNT')" >&2
  exit 2
fi
export COLAB_ACCOUNT="ow"

DEFAULT_CUTOFF=$(python3 -c "import datetime; print(int(datetime.datetime(2026,12,28,10,0,0).timestamp()))")
DEFAULT_VM_OFF=$(python3 -c "import datetime; print(int(datetime.datetime(2026,12,28,13,0,0).timestamp()))")
CUTOFF_EPOCH="${1:-$DEFAULT_CUTOFF}"
MAX_SEC="${2:-10500}"
MAX_UNITS="${3:-8.2}"
SPACE_SEC="${4:-330}"
START_TRY="${5:-1}"
HARD_VM_OFF_EPOCH="${E3N_HARD_VM_OFF_EPOCH:-$DEFAULT_VM_OFF}"

MAX_SESSIONS="${E3N_MAX_SESSIONS:-3}"
MAX_TOTAL_UNITS="${E3N_MAX_TOTAL_UNITS:-24.6}"
MULTI_SESSION="${E3N_MULTI_SESSION:-1}"
STUDIES="${E3N_STUDIES:-e3_1_swap e3_4_cueswap e3_3_stress}"
GPU_MEM="${E3N_GPU_MEM:-0.95}"
CACHE_CHUNK="${E3N_CACHE_CHUNK:-64}"
MAX_MODEL_LEN="${E3N_MAX_MODEL_LEN:-16384}"
MAX_TOKENS="${E3N_MAX_TOKENS:-4096}"
MAX_STEPS="${E3N_MAX_STEPS:-8}"
STAGE1_EPISODES="${E3N_STAGE1_EPISODES:-$ROOT/results/crossover/test_nemotron-nano-9b-v2/episodes.jsonl.gz}"

WAIT_GATE="${E3N_WAIT_GATE:-1}"
WAIT_CHECK_SEC="${E3N_WAIT_CHECK_SEC:-300}"
WAIT_POLL_SEC="${E3N_WAIT_POLL_SEC:-120}"
SUP_POLL_SEC="${E3N_SUP_POLL_SEC:-180}"
SUP_WAIT_POLL_SEC="${E3N_SUP_WAIT_POLL_SEC:-30}"
STOP_RETRY_SLEEP_SEC="${E3N_STOP_RETRY_SEC:-30}"
PAPER2_PATTERN="${E3N_PAPER2_PATTERN:-authority\\.colab\\.driver}"

RUN_TAG="e3_nemo9b"
LOCAL_OUT="${E3N_LOCAL_OUT:-$ROOT/results/stage2_raw/e3_nemotron-nano-9b-v2}"
REMOTE_OUT="/content/out/e3_nemotron-nano-9b-v2"

mkdir -p "$ROOT/.aris/local" "$LOCAL_OUT"
LOG="${E3N_DRIVER_LOG:-$ROOT/.aris/local/e3_nemotron_driver_ow.log}"
PIDFILE="${E3N_DRIVER_PIDFILE:-$ROOT/.aris/local/e3_nemotron_driver_ow.pid}"
STATEFILE="${E3N_STATEFILE:-$ROOT/.aris/local/e3_nemotron_active_session_ow.txt}"
HISTORY_FILE="$LOCAL_OUT/session_history.jsonl"
echo "$$" > "$PIDFILE"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >> "$LOG"
}

paper2_running() {
  if [ -n "${E3N_PAPER2_FLAG_FILE:-}" ] && [ -f "${E3N_PAPER2_FLAG_FILE}" ]; then
    return 0
  fi
  pgrep -f "$PAPER2_PATTERN" >/dev/null 2>&1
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

find_own_e3n_session() {
  local sess_list="$1"
  printf '%s\n' "$sess_list" | grep -oE "it-ow-l4-e3nr[0-9]+" | head -1 || true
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

e3n_is_complete() {
  python3 - "$LOCAL_OUT" "$STUDIES" <<'PY'
import json, sys
from pathlib import Path
out_dir = Path(sys.argv[1])
studies = [s for s in sys.argv[2].split() if s.strip()]
summ_p = out_dir / "e3_summary.json"
if not summ_p.exists() or summ_p.stat().st_size == 0:
    raise SystemExit(1)
try:
    data = json.loads(summ_p.read_text(encoding="utf-8"))
except Exception:
    raise SystemExit(1)
res = data.get("results", {})
for st in studies:
    if st not in res or res[st].get("skipped_existing"):
        raise SystemExit(1)
    gz = out_dir / f"{st}.jsonl.gz"
    if not gz.exists() or gz.stat().st_size == 0:
        raise SystemExit(1)
raise SystemExit(0)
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
  log "ACCOUNT_VERIFIED account=$ACCOUNT model=nemotron-nano-9b-v2 gpu_order='L4' balance=${bal:-?}"
}

bootstrap_and_run_session() {
  local sess="$1"
  local start_ts start_bal now_s eff_max_sec rem_total eff_max_units
  local sup_log sup_pidfile sup_pid remote_cmd s_try started_ok
  local n_sess used_u setup_retries next_sess_num end_bal used_this outcome_line outcome_kind outcome_detail
  read -r n_sess used_u setup_retries <<< "$(ledger_stats)"
  next_sess_num=$((n_sess + 1))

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
    eff_max_sec="${E3N_MIN_EFF_SEC:-60}"
  fi
  [ "$eff_max_sec" -lt "${E3N_MIN_EFF_SEC:-60}" ] && eff_max_sec="${E3N_MIN_EFF_SEC:-60}"

  rem_total=$(python3 -c "print(f'{max(0.5, float($MAX_TOTAL_UNITS) - float($used_u)):.2f}')")
  eff_max_units=$(python3 -c "print(f'{min(float($MAX_UNITS), float($rem_total)):.2f}')")

  sup_log="${SUPERVISOR_LOG:-${SUPERVISOR_LOG_DIR:-$ROOT/.aris/local}/supervisor_${sess}.log}"
  sup_pidfile="${SUPERVISOR_PIDFILE:-${SUPERVISOR_LOG_DIR:-$ROOT/.aris/local}/supervisor_${sess}.pid}"

  log "ALLOCATED account=$ACCOUNT session=$sess gpu_type=L4-24GB session_num=${next_sess_num}/${MAX_SESSIONS} start='$start_ts' balance=$start_bal eff_max_sec=$eff_max_sec max_units=$eff_max_units (used_so_far=${used_u}/${MAX_TOTAL_UNITS})"
  printf 'account=%s\nsession=%s\ngpu_type=L4-24GB\nmodel=nemotron-nano-9b-v2\nsession_num=%s\nstart=%s\nbalance=%s\neff_max_sec=%s\nmax_units=%s\nsup_log=%s\n' \
    "$ACCOUNT" "$sess" "$next_sess_num" "$start_ts" "$start_bal" "$eff_max_sec" "$eff_max_units" "$sup_log" > "$STATEFILE"
  append_ledger event=start account="$ACCOUNT" session="$sess" gpu_type="L4-24GB" model="nemotron-nano-9b-v2" \
    session_num="$next_sess_num" start_bal="$start_bal" eff_max_sec="$eff_max_sec" max_units="$eff_max_units"

  # 1. Start detached supervisor IMMEDIATELY (BEFORE upload & setup!) so wall-clock caps track full VM lifetime.
  COLAB_ACCOUNT="$ACCOUNT" SUPERVISOR_LOG="$sup_log" SUPERVISOR_PIDFILE="$sup_pidfile" \
    nohup bash "$ROOT/scripts/stage2/colab_supervisor.sh" \
    "$sess" "$RUN_TAG" "$REMOTE_OUT" "$LOCAL_OUT" \
    "$eff_max_sec" "$eff_max_units" "$SUP_POLL_SEC" </dev/null >/dev/null 2>&1 &
  sup_pid=$!
  log "SUPERVISOR_LAUNCHED pid=$sup_pid account=$ACCOUNT sess=$sess max_sec=$eff_max_sec max_units=$eff_max_units sup_log=$sup_log"
  printf 'supervisor_pid=%s\n' "$sup_pid" >> "$STATEFILE"

  # 2. Push code + Nemotron's own Stage-1 episodes.jsonl.gz.
  log "PUSHING code + Stage-1 Nemotron episodes to $sess"
  if ! COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" push "$sess" "$STAGE1_EPISODES" >> "$LOG" 2>&1; then
    log "WARN: push failed once, retrying"
    sleep 5
    COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" push "$sess" "$STAGE1_EPISODES" >> "$LOG" 2>&1 || true
  fi

  # 3. Upload ONLY saved `cache.jsonl` (NEVER finished `.jsonl.gz` files!) so `run_e3_live.py`
  #    replays completed studies from cache in <1s and populates full metrics in `e3_summary.json`.
  if [ -s "$LOCAL_OUT/cache.jsonl" ]; then
    log "UPLOADING resume file cache.jsonl ($(wc -l < "$LOCAL_OUT/cache.jsonl" | tr -d ' ') rows)"
    COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" pushfile "$sess" \
      "$LOCAL_OUT/cache.jsonl" "$REMOTE_OUT/cache.jsonl" >> "$LOG" 2>&1 || true
  fi

  # 4. Launch setup + run_e3_live.py (NO --effort, --gpu-mem 0.95, --cache-chunk 64) as ONE detached VM job.
  remote_cmd="bash scripts/colab_setup.sh && /content/venv/bin/python scripts/stage2/run_e3_live.py --model nemotron-nano-9b-v2 --split test --studies ${STUDIES} --stage1-episodes /content/inputs/episodes.jsonl.gz --max-model-len ${MAX_MODEL_LEN} --gpu-mem ${GPU_MEM} --cache-chunk ${CACHE_CHUNK} --max-tokens ${MAX_TOKENS} --max-steps ${MAX_STEPS} --out ${REMOTE_OUT}"
  log "STARTING detached setup + run_e3_live.py (nemotron-nano-9b-v2, gpu_mem=${GPU_MEM}, cache_chunk=${CACHE_CHUNK}, studies='${STUDIES}') on $sess"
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
    log "ERROR: failed to launch detached E3-Nemotron job on $sess after 3 attempts; retrying stop until confirmed gone (keeping supervisor pid=$sup_pid alive)"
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
    append_ledger event=end account="$ACCOUNT" session="$sess" gpu_type="L4-24GB" session_num="$next_sess_num" \
      start_bal="$start_bal" end_bal="?" units_used="$eff_max_units" outcome="STOP_ERROR" detail="start_failed_3x"
    rm -f "$PIDFILE"
    exit 1
  fi

  if [ "$MULTI_SESSION" != "1" ]; then
    log "DRIVER_HANDOFF_COMPLETE account=$ACCOUNT sess=$sess sup_pid=$sup_pid"
    rm -f "$PIDFILE"
    exit 0
  fi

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
  if e3n_is_complete; then
    append_ledger event=end account="$ACCOUNT" session="$sess" gpu_type="L4-24GB" session_num="$next_sess_num" \
      start_bal="$start_bal" end_bal="$end_bal" units_used="$used_this" outcome="COMPLETE" detail="all_studies_complete"
    log "E3_NEMOTRON_COMPLETE sess=$sess units_used=$used_this local_out=$LOCAL_OUT"
    rm -f "$PIDFILE"
    exit 0
  fi

  outcome_line=$(classify_session_outcome "$sup_log" "$LOCAL_OUT/${RUN_TAG}.log" "$setup_retries")
  outcome_kind="${outcome_line%% *}"
  outcome_detail="${outcome_line#* }"
  append_ledger event=end account="$ACCOUNT" session="$sess" gpu_type="L4-24GB" session_num="$next_sess_num" \
    start_bal="$start_bal" end_bal="$end_bal" units_used="$used_this" outcome="$outcome_kind" detail="$outcome_detail"
  log "SESSION_ENDED sess=$sess start_bal=$start_bal end_bal=$end_bal units_used=$used_this outcome=$outcome_kind detail=$outcome_detail"

  if [ "$outcome_kind" = "CONTINUE" ] || [ "$outcome_kind" = "RETRY_SETUP_NETWORK" ]; then
    return 0
  fi

  log "STOPPED_ON_SESSION_ERROR sess=$sess outcome=$outcome_kind detail=$outcome_detail (not repeating failed run)"
  rm -f "$PIDFILE"
  exit 1
}

log "DRIVER_STARTED pid=$$ account=$ACCOUNT model=nemotron-nano-9b-v2 gpu_order='L4' cutoff_epoch=$CUTOFF_EPOCH hard_vm_off=$HARD_VM_OFF_EPOCH max_sec=$MAX_SEC max_units=$MAX_UNITS max_sessions=$MAX_SESSIONS max_total_units=$MAX_TOTAL_UNITS gpu_mem=$GPU_MEM cache_chunk=$CACHE_CHUNK studies='$STUDIES' space_sec=$SPACE_SEC start_try=$START_TRY wait_gate=$WAIT_GATE multi_session=$MULTI_SESSION"

verify_account_balance_guard

if [ "$WAIT_GATE" = "1" ]; then
  CLEAR_STREAK=0
  while [ "$CLEAR_STREAK" -lt 2 ]; do
    NOW=$(date +%s)
    if [ "$NOW" -ge "$CUTOFF_EPOCH" ]; then
      log "STOPPED_AT_CUTOFF during WAIT_GATE"
      rm -f "$PIDFILE"
      exit 0
    fi
    if paper2_running; then
      log "STOPPED_PAPER2_DETECTED Paper 2 (authority.colab.driver) running on account=ow; yielding immediately"
      rm -f "$PIDFILE"
      exit 0
    fi
    ST=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" status 2>&1 || true)
    ACC_FREE=0
    if printf '%s\n' "$ST" | grep -q "Active assignments: 0"; then
      ACC_FREE=1
    fi
    if [ "$ACC_FREE" -eq 1 ]; then
      CLEAR_STREAK=$((CLEAR_STREAK + 1))
      log "WAIT_GATE clear check ${CLEAR_STREAK}/2 (account=ow paper2=0 active_assignments=0)"
      if [ "$CLEAR_STREAK" -lt 2 ]; then
        sleep "$WAIT_CHECK_SEC"
      fi
    else
      CLEAR_STREAK=0
      log "WAIT_GATE holding (account=ow active_assignments!=0); rechecking in ${WAIT_POLL_SEC}s"
      sleep "$WAIT_POLL_SEC"
    fi
  done
  log "WAIT_GATE_PASSED starting L4 search on account=ow"
fi

TRY=$((START_TRY - 1))
while true; do
  if e3n_is_complete; then
    log "E3_NEMOTRON_ALREADY_COMPLETE local_out=$LOCAL_OUT"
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

  if paper2_running; then
    log "STOPPED_PAPER2_DETECTED Paper 2 (authority.colab.driver) appeared before GPU allocation; yielding immediately"
    rm -f "$PIDFILE"
    exit 0
  fi

  if ! pmset -g batt 2>/dev/null | grep -q "AC Power"; then
    log "WAIT: Mac on battery power; sleeping ${SPACE_SEC}s"
    sleep "$SPACE_SEC"
    continue
  fi

  ST=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" status 2>&1 || true)
  if ! printf '%s\n' "$ST" | grep -q "Active assignments: 0"; then
    if CLEAR_SESS=$(get_clear_sessions); then
      OWN_LIVE=$(find_own_e3n_session "$CLEAR_SESS")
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

  TRY=$((TRY + 1))
  SESS="it-ow-l4-e3nr${TRY}"
  log "TRY_${TRY} requesting L4 account=$ACCOUNT session=$SESS"

  OUT=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" new_probe L4 "$SESS" 75 2>&1 || true)
  if printf '%s\n' "$OUT" | grep -qiE "precondition failed|too many active sessions"; then
    if CLEAR_SESS=$(get_clear_sessions); then
      OWN_LIVE=$(find_own_e3n_session "$CLEAR_SESS")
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
    OWN_LIVE=$(find_own_e3n_session "$CLEAR_SESS")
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
  log "TRY_${TRY} no_capacity gpu=L4 ($SUMMARY); sleeping ${SPACE_SEC}s"
  sleep "$SPACE_SEC"
done
