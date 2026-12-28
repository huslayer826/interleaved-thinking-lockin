#!/usr/bin/env bash
# Detached Mac-side multi-session acquisition + bootstrap driver for Paper 3 Stage-2 Block E5
# (real public InterCode-SQL / Spider 1.0 dev, 943 non-empty tasks across 20 DBs, `gpt-oss-20b`, L4).
#
# Designed to run from the isolated E5 git worktree while sharing the MAIN checkout's
# friend-account CLI lock (`COLAB_LOCK_DIR`) and session file (`COLAB_CFG`) so both checkouts
# strictly serialize all `colab` CLI calls and share session state.
#
# Usage:
#   COLAB_ACCOUNT=fr E5_HARD_VM_OFF_EPOCH=1798473600 \
#     nohup bash scripts/stage2/colab_e5_intercode_driver.sh [cutoff_epoch] [max_sec] [max_units] [space_sec] [start_try] </dev/null >/dev/null 2>&1 &
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export SSL_CERT_FILE=/etc/ssl/cert.pem

ACCOUNT="${COLAB_ACCOUNT:-fr}"
if [ "$ACCOUNT" != "fr" ]; then
  echo "colab_e5_intercode_driver.sh is scoped to COLAB_ACCOUNT=fr (got '$ACCOUNT')" >&2
  exit 2
fi
export COLAB_ACCOUNT="fr"

# Share lock & session config with main checkout by default so two checkouts never collide!
DEFAULT_MAIN_REPO="$(cd "$ROOT/.." && pwd)/interleaved-thinking-lockin"
MAIN_REPO="${E5_MAIN_REPO:-$DEFAULT_MAIN_REPO}"
export COLAB_LOCK_DIR="${COLAB_LOCK_DIR:-$MAIN_REPO/.aris/local/colab_cli_fr.lock}"
export COLAB_CFG="${COLAB_CFG:-$MAIN_REPO/.aris/local/colab_sessions_fr.json}"

DEFAULT_CUTOFF=$(python3 -c "import datetime; print(int(datetime.datetime(2026,12,28,8,0,0).timestamp()))")
DEFAULT_VM_OFF=$(python3 -c "import datetime; print(int(datetime.datetime(2026,12,28,11,0,0).timestamp()))")
CUTOFF_EPOCH="${1:-$DEFAULT_CUTOFF}"
MAX_SEC="${2:-10500}"
MAX_UNITS="${3:-8.2}"
SPACE_SEC="${4:-330}"
START_TRY="${5:-1}"
HARD_VM_OFF_EPOCH="${E5_HARD_VM_OFF_EPOCH:-$DEFAULT_VM_OFF}"

MODEL="${E5_MODEL:-gpt-oss-20b}"
POLICIES="${E5_POLICIES:-keep_all strip_all keep_remind isolated_notes_strip error_gated_evict}"
EFFORT="${E5_EFFORT:-medium}"
MAX_TURNS="${E5_MAX_TURNS:-8}"
MAX_TOKENS="${E5_MAX_TOKENS:-2048}"
NOTE_MAX_TOKENS="${E5_NOTE_MAX_TOKENS:-4096}"
MAX_MODEL_LEN="${E5_MAX_MODEL_LEN:-16384}"
GPU_MEM="${E5_GPU_MEM:-0.90}"
CACHE_CHUNK="${E5_CACHE_CHUNK:-128}"
MAX_SESSIONS="${E5_MAX_SESSIONS:-2}"
MAX_TOTAL_UNITS="${E5_MAX_TOTAL_UNITS:-16.4}"
MULTI_SESSION="${E5_MULTI_SESSION:-1}"
RUN_SMOKE="${E5_RUN_SMOKE:-1}"
SMOKE_MIN_SUBMITTED_PP="${E5_SMOKE_MIN_SUBMITTED_PP:-50.0}"
SMOKE_MIN_REFUTING_TURNS="${E5_SMOKE_MIN_REFUTING_TURNS:-1}"
SUP_POLL_SEC="${E5_SUP_POLL_SEC:-180}"
SUP_WAIT_POLL_SEC="${E5_SUP_WAIT_POLL_SEC:-30}"
STOP_RETRY_SLEEP_SEC="${E5_STOP_RETRY_SEC:-30}"
PAPER1_PATTERN="${E5_PAPER1_PATTERN:-[Pp]ython[0-9.]*( -[A-Za-z]+)* ([^ ]*/)?run_(confidence|e1)\\.py}"

RUN_TAG="e5_${MODEL}_intercode_sql"
SMOKE_TAG="${RUN_TAG}_smoke"
LOCAL_OUT="${E5_LOCAL_OUT:-$MAIN_REPO/results/stage2_raw/${RUN_TAG}}"
REMOTE_OUT="/content/out/${RUN_TAG}"
REMOTE_SMOKE_OUT="/content/out/${SMOKE_TAG}"

mkdir -p "$MAIN_REPO/.aris/local" "$LOCAL_OUT"
LOG="${E5_DRIVER_LOG:-$MAIN_REPO/.aris/local/${RUN_TAG}_driver_${ACCOUNT}.log}"
PIDFILE="${E5_DRIVER_PIDFILE:-$MAIN_REPO/.aris/local/${RUN_TAG}_driver_${ACCOUNT}.pid}"
STATEFILE="${E5_STATEFILE:-$MAIN_REPO/.aris/local/${RUN_TAG}_active_session_${ACCOUNT}.txt}"
HISTORY_FILE="$LOCAL_OUT/session_history.jsonl"
echo "$$" > "$PIDFILE"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >> "$LOG"
}

paper1_running() {
  if [ -n "${E5_PAPER1_FLAG_FILE:-}" ] && [ -f "${E5_PAPER1_FLAG_FILE}" ]; then
    return 0
  fi
  pgrep -f "$PAPER1_PATTERN" >/dev/null 2>&1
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

find_own_e5_session() {
  local sess_list="$1"
  printf '%s\n' "$sess_list" | grep -oE "it-fr-l4-e5r[0-9]+" | head -1 || true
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

e5_is_complete() {
  python3 - "$LOCAL_OUT" "$POLICIES" <<'PY'
import json, sys
from pathlib import Path
out_dir = Path(sys.argv[1])
req_pols = {p for p in sys.argv[2].split() if p.strip()}
summ_p = out_dir / "e5_summary.json"
ep_p = out_dir / "e5_episodes.jsonl.gz"
if not summ_p.exists() or summ_p.stat().st_size == 0 or not ep_p.exists() or ep_p.stat().st_size == 0:
    raise SystemExit(1)
try:
    data = json.loads(summ_p.read_text(encoding="utf-8"))
except Exception:
    raise SystemExit(1)
done_pols = {c.get("policy") for c in data.get("cells", [])}
if not req_pols.issubset(done_pols):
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
  if [ -n "$bal" ]; then
    local ok
    ok=$(python3 -c "print(1 if float('$bal') < 500.0 else 0)" 2>/dev/null || echo 0)
    if [ "$ok" != "1" ]; then
      log "ERROR: COLAB_ACCOUNT=fr balance=${bal} looks like Omar's account (>=500); refusing to proceed!"
      rm -f "$PIDFILE"
      exit 3
    fi
  fi
  log "ACCOUNT_VERIFIED account=$ACCOUNT model=$MODEL gpu_order='L4' balance=${bal:-?} lock_dir=$COLAB_LOCK_DIR cfg=$COLAB_CFG"
}

bootstrap_and_run_session() {
  local sess="$1"
  local start_ts start_bal now_s eff_max_sec rem_total eff_max_units is_resume
  local sup_log sup_pidfile sup_pid smoke_prefix effort_arg remote_cmd s_try started_ok
  local n_sess used_u setup_retries next_sess_num end_bal used_this outcome_line outcome_kind outcome_detail
  read -r n_sess used_u setup_retries <<< "$(ledger_stats)"
  next_sess_num=$((n_sess + 1))
  is_resume=0
  [ -s "$LOCAL_OUT/cache.jsonl" ] && is_resume=1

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
    eff_max_sec="${E5_MIN_EFF_SEC:-60}"
  fi
  [ "$eff_max_sec" -lt "${E5_MIN_EFF_SEC:-60}" ] && eff_max_sec="${E5_MIN_EFF_SEC:-60}"

  rem_total=$(python3 -c "print(f'{max(0.5, float($MAX_TOTAL_UNITS) - float($used_u)):.2f}')")
  eff_max_units=$(python3 -c "print(f'{min(float($MAX_UNITS), float($rem_total)):.2f}')")

  sup_log="${SUPERVISOR_LOG:-${SUPERVISOR_LOG_DIR:-$MAIN_REPO/.aris/local}/supervisor_${sess}.log}"
  sup_pidfile="${SUPERVISOR_PIDFILE:-${SUPERVISOR_LOG_DIR:-$MAIN_REPO/.aris/local}/supervisor_${sess}.pid}"

  log "ALLOCATED account=$ACCOUNT session=$sess gpu_type=L4-24GB session_num=${next_sess_num}/${MAX_SESSIONS} start='$start_ts' balance=$start_bal eff_max_sec=$eff_max_sec max_units=$eff_max_units (used_so_far=${used_u}/${MAX_TOTAL_UNITS})"
  printf 'account=%s\nsession=%s\ngpu_type=L4-24GB\nmodel=%s\nsession_num=%s\nstart=%s\nbalance=%s\neff_max_sec=%s\nmax_units=%s\nsup_log=%s\n' \
    "$ACCOUNT" "$sess" "$MODEL" "$next_sess_num" "$start_ts" "$start_bal" "$eff_max_sec" "$eff_max_units" "$sup_log" > "$STATEFILE"
  append_ledger event=start account="$ACCOUNT" session="$sess" gpu_type="L4-24GB" model="$MODEL" suite="intercode_sql" \
    session_num="$next_sess_num" start_bal="$start_bal" eff_max_sec="$eff_max_sec" max_units="$eff_max_units"

  # 1. Start detached supervisor IMMEDIATELY (BEFORE upload & setup!) sharing the same lock/cfg.
  COLAB_ACCOUNT="$ACCOUNT" COLAB_LOCK_DIR="$COLAB_LOCK_DIR" COLAB_CFG="$COLAB_CFG" \
    SUPERVISOR_LOG="$sup_log" SUPERVISOR_PIDFILE="$sup_pidfile" \
    nohup bash "$ROOT/scripts/stage2/colab_supervisor.sh" \
    "$sess" "$RUN_TAG" "$REMOTE_OUT" "$LOCAL_OUT" \
    "$eff_max_sec" "$eff_max_units" "$SUP_POLL_SEC" </dev/null >/dev/null 2>&1 &
  sup_pid=$!
  log "SUPERVISOR_LAUNCHED pid=$sup_pid account=$ACCOUNT sess=$sess max_sec=$eff_max_sec max_units=$eff_max_units sup_log=$sup_log"
  printf 'supervisor_pid=%s\n' "$sup_pid" >> "$STATEFILE"

  # 2. Push code + data/intercode_sql (included automatically by colab_s2.sh push in this worktree).
  log "PUSHING code + data/intercode_sql to $sess"
  if ! COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" push "$sess" >> "$LOG" 2>&1; then
    log "WARN: push failed once, retrying"
    sleep 5
    COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" push "$sess" >> "$LOG" 2>&1 || true
  fi

  # 3. Upload ONLY saved `cache.jsonl` on resume (hardened 5x retry + byte-size verify + stop-on-fail).
  if [ "$is_resume" -eq 1 ] && [ -s "$LOCAL_OUT/cache.jsonl" ]; then
    log "UPLOADING resume file cache.jsonl ($(wc -l < "$LOCAL_OUT/cache.jsonl" | tr -d ' ') rows)"
    COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" pushfile "$sess" \
      "$LOCAL_OUT/cache.jsonl" "$REMOTE_OUT/cache.jsonl" >> "$LOG" 2>&1 || true
  fi

  effort_arg=""
  if [ -n "$EFFORT" ]; then
    effort_arg="--effort ${EFFORT}"
  fi

  # 4. Isolated smoke check (--per-db 4 = 80 stratified tasks across all 20 DBs & all 4 hardness levels
  #    x 2 policies, own folder/tag) on fresh run. Logs refuting turns & aborts if broken/no refutations.
  smoke_prefix=""
  if [ "$RUN_SMOKE" = "1" ] && [ "$is_resume" -eq 0 ]; then
    smoke_prefix="(mkdir -p ${REMOTE_SMOKE_OUT} && /content/venv/bin/python scripts/stage2/run_e5_benchmarks.py --model ${MODEL} --suite intercode_sql --per-db 4 --policies keep_all strip_all ${effort_arg} --max-turns ${MAX_TURNS} --max-tokens ${MAX_TOKENS} --note-max-tokens ${NOTE_MAX_TOKENS} --max-model-len ${MAX_MODEL_LEN} --gpu-mem ${GPU_MEM} --cache-chunk ${CACHE_CHUNK} --min-submitted-pp ${SMOKE_MIN_SUBMITTED_PP} --min-refuting-turns ${SMOKE_MIN_REFUTING_TURNS} --out ${REMOTE_SMOKE_OUT} > ${REMOTE_SMOKE_OUT}/${SMOKE_TAG}.log 2>&1 && { echo '=== E5 SMOKE PASSED ==='; grep -aE '\[E5\] SUMMARY|DONE E5' ${REMOTE_SMOKE_OUT}/${SMOKE_TAG}.log || true; } || { rc=\$?; echo \"=== E5 SMOKE FAILED (rc=\$rc) tail -n 40 ===\"; tail -n 40 ${REMOTE_SMOKE_OUT}/${SMOKE_TAG}.log 2>&1 || true; exit \$rc; }) && "
  fi

  remote_cmd="bash scripts/colab_setup.sh && ${smoke_prefix}/content/venv/bin/python scripts/stage2/run_e5_benchmarks.py --model ${MODEL} --suite intercode_sql --policies ${POLICIES} ${effort_arg} --max-turns ${MAX_TURNS} --max-tokens ${MAX_TOKENS} --note-max-tokens ${NOTE_MAX_TOKENS} --max-model-len ${MAX_MODEL_LEN} --gpu-mem ${GPU_MEM} --cache-chunk ${CACHE_CHUNK} --out ${REMOTE_OUT}"
  log "STARTING detached setup + E5 InterCode-SQL (model=${MODEL}, effort=${EFFORT}, note_max_tokens=${NOTE_MAX_TOKENS}, policies='${POLICIES}') on $sess"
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
    log "ERROR: failed to launch detached E5 job on $sess after 3 attempts; retrying stop until confirmed gone (keeping supervisor pid=$sup_pid alive)"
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
  if e5_is_complete; then
    append_ledger event=end account="$ACCOUNT" session="$sess" gpu_type="L4-24GB" session_num="$next_sess_num" \
      start_bal="$start_bal" end_bal="$end_bal" units_used="$used_this" outcome="COMPLETE" detail="all_policies_complete"
    log "E5_COMPLETE model=$MODEL sess=$sess units_used=$used_this local_out=$LOCAL_OUT"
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

log "DRIVER_STARTED pid=$$ account=$ACCOUNT model=$MODEL suite=intercode_sql gpu_order='L4' cutoff_epoch=$CUTOFF_EPOCH hard_vm_off=$HARD_VM_OFF_EPOCH max_sec=$MAX_SEC max_units=$MAX_UNITS max_sessions=$MAX_SESSIONS max_total_units=$MAX_TOTAL_UNITS note_max_tokens=$NOTE_MAX_TOKENS policies='$POLICIES' space_sec=$SPACE_SEC start_try=$START_TRY lock_dir=$COLAB_LOCK_DIR cfg=$COLAB_CFG"

verify_account_balance_guard

TRY=$((START_TRY - 1))
while true; do
  if e5_is_complete; then
    log "E5_ALREADY_COMPLETE local_out=$LOCAL_OUT"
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

  if paper1_running; then
    log "STOPPED_OWNER_RETURNED Paper 1 runner detected on friend account; yielding immediately"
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
      OWN_LIVE=$(find_own_e5_session "$CLEAR_SESS")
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
  SESS="it-fr-l4-e5r${TRY}"
  log "TRY_${TRY} requesting L4 account=$ACCOUNT session=$SESS"

  OUT=$(COLAB_ACCOUNT="$ACCOUNT" bash "$ROOT/scripts/stage2/colab_s2.sh" new_probe L4 "$SESS" 75 2>&1 || true)
  if printf '%s\n' "$OUT" | grep -qiE "precondition failed|too many active sessions"; then
    if CLEAR_SESS=$(get_clear_sessions); then
      OWN_LIVE=$(find_own_e5_session "$CLEAR_SESS")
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
    OWN_LIVE=$(find_own_e5_session "$CLEAR_SESS")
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
