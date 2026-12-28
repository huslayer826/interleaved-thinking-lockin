#!/usr/bin/env bash
# Hardened Stage-2 Colab helper (zero SSH SIGTTOU hangs, strict outer timeouts on EVERY call).
# Supports both Omar's account (`it-ow-*`, default config) and Friend's account (`it-fr-*`, via COLAB_CFG).
# Never touches any non-`it-` session.
#
# Usage:
#   COLAB_ACCOUNT=ow|fr scripts/stage2/colab_s2.sh <cmd> ...
#   new <L4|A100|A100-80GB|G4|H100> <session>
#   push <session> [extra_file ...]
#   exec <session> <bash_cmd> [timeout_sec]
#   start <session> <tag> <bash_cmd>
#   poll <session> <tag>
#   pull <session> <remote_dir> <local_dir>
#   pullfile <session> <remote_file> <local_file>
#   pushfile <session> <local_file> <remote_file>
#   stop <session>
#   status
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
export SSL_CERT_FILE=/etc/ssl/cert.pem

ACCOUNT="${COLAB_ACCOUNT:-ow}"
if [ "$ACCOUNT" = "fr" ]; then
  CFG="${COLAB_CFG:-$ROOT/.aris/local/colab_sessions_fr.json}"
  LOCKNAME="colab_cli_fr.lock"
  FR_CRED="${COLAB_FR_CRED:-$HOME/.config/colab-cli-friend/adc.json}"
else
  CFG="${COLAB_CFG:-$ROOT/.aris/local/colab_sessions.json}"
  LOCKNAME="colab_cli.lock"
  FR_CRED=""
fi
OAUTH="${COLAB_OAUTH:-}"

c_to() {
  local tsec="$1"; shift
  local lockdir="${COLAB_LOCK_DIR:-$ROOT/.aris/local/$LOCKNAME}"
  mkdir -p "$(dirname "$lockdir")"
  local waited=0
  while ! mkdir "$lockdir" 2>/dev/null; do
    # Clear stale lock if owning PID is gone.
    local owner=""
    [ -f "$lockdir/pid" ] && owner=$(cat "$lockdir/pid" 2>/dev/null || true)
    if [ -n "$owner" ] && ! kill -0 "$owner" 2>/dev/null; then
      rm -rf "$lockdir" 2>/dev/null || true
      continue
    fi
    sleep 1
    waited=$((waited + 1))
    if [ "$waited" -ge 360 ]; then
      echo "colab_cli lock timeout after 360s (owner=${owner:-?})" >&2
      return 124
    fi
  done
  echo "$$" > "$lockdir/pid"
  local rc=0
  if [ "$ACCOUNT" = "fr" ]; then
    GOOGLE_APPLICATION_CREDENTIALS="$FR_CRED" timeout "$tsec" colab --auth adc --config "$CFG" "$@" || rc=$?
  elif [ -n "$OAUTH" ]; then
    timeout "$tsec" colab --config "$CFG" -c "$OAUTH" "$@" || rc=$?
  else
    timeout "$tsec" colab --config "$CFG" "$@" || rc=$?
  fi
  rm -rf "$lockdir" 2>/dev/null || true
  return "$rc"
}

own() {
  case "$1" in
    it-ow-*|it-fr-*) ;;
    *) echo "refusing: '$1' is not an it-ow-* or it-fr-* session" >&2; exit 2 ;;
  esac
}

run_py_bash() {
  local sess="$1" cmd="$2" tsec="${3:-120}"
  own "$sess"
  local inner_t=$((tsec > 15 ? tsec - 10 : tsec))
  local py
  py=$(python3 - "$cmd" <<'PY'
import sys
cmd = sys.argv[1]
print(
    f"import subprocess, sys; "
    f"r = subprocess.run(['bash', '-lc', {cmd!r}], capture_output=True, text=True); "
    f"print(r.stdout, end=''); "
    f"print(r.stderr, end='', file=sys.stderr); "
    f"sys.exit(r.returncode)"
)
PY
)
  c_to "$tsec" exec -s "$sess" --timeout "$inner_t" <<< "$py"
}

case "${1:-}" in
  new)
    gpu="$2"; sess="$3"; own "$sess"
    case "$gpu" in
      L4|A100|G4|H100) c_to 180 new -s "$sess" --gpu "$gpu" ;;
      A100-80GB) c_to 180 new -s "$sess" --gpu A100 --high-mem ;;
      *) echo "unsupported gpu '$gpu' (use L4|A100|A100-80GB|G4|H100)" >&2; exit 2 ;;
    esac
    ;;
  new_probe)
    gpu="$2"; sess="$3"; tsec="${4:-75}"; own "$sess"
    case "$gpu" in
      L4|A100|G4|H100) c_to "$tsec" --logtostderr new -s "$sess" --gpu "$gpu" ;;
      A100-80GB) c_to "$tsec" --logtostderr new -s "$sess" --gpu A100 --high-mem ;;
      *) echo "unsupported gpu '$gpu'" >&2; exit 2 ;;
    esac
    ;;
  push)
    sess="$2"; shift 2; own "$sess"
    local_push_tgz="/tmp/itlock_s2_push_${sess}_$$.tgz"
    archive_paths=(itlock scripts tests pyproject.toml)
    [ -d data/intercode_sql ] && archive_paths+=(data/intercode_sql)
    git archive --format=tar.gz -o "$local_push_tgz" HEAD -- "${archive_paths[@]}"
    c_to 180 upload -s "$sess" "$local_push_tgz" /content/itlock.tgz
    rm -f "$local_push_tgz"
    moves=""
    for extra in "$@"; do
      base="$(basename "$extra")"
      c_to 180 upload -s "$sess" "$extra" "/content/_in_$base"
      moves="$moves mv /content/_in_$base /content/inputs/$base &&"
    done
    run_py_bash "$sess" "mkdir -p /content/itlock /content/out /content/inputs && $moves tar xzf /content/itlock.tgz -C /content/itlock && echo $(git rev-parse HEAD) > /content/itlock/COMMIT && cat /content/itlock/COMMIT" 120
    ;;
  exec)
    run_py_bash "$2" "$3" "${4:-180}"
    ;;
  start)
    sess="$2"; tag="$3"; cmd="$4"; own "$sess"
    py=$(python3 - "$tag" "$cmd" <<'PY'
import sys
tag, cmd = sys.argv[1], sys.argv[2]
wrapped = f"{cmd}; echo \"EXIT $?\""
print(
    "import os, subprocess, time; "
    "os.makedirs('/content/out', exist_ok=True); "
    f"fh = open('/content/out/{tag}.log', 'ab', buffering=0); "
    "env = dict(os.environ, PYTHONPATH='.', HF_HUB_ENABLE_HF_TRANSFER='1', PATH='/content/venv/bin:' + os.environ.get('PATH', '')); "
    f"p = subprocess.Popen(['bash', '-lc', {wrapped!r}], cwd='/content/itlock', env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True); "
    "fh.close(); "
    "print(f'STARTED_REMOTE_PID={p.pid}')"
)
PY
)
    c_to 90 exec -s "$sess" --timeout 80 <<< "$py"
    ;;
  poll)
    sess="$2"; tag="$3"; own "$sess"
    run_py_bash "$sess" "grep -aE '\[E[2345]\]|turn |wrote|DONE|EXIT|MASK VERIFICATION|Error|Traceback|SETUP_OK' /content/out/$tag.log | tail -12; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader" 60
    ;;
  pull)
    sess="$2"; rdir="$3"; ldir="$4"; own "$sess"
    mkdir -p "$ldir"
    local_out_tgz="/tmp/itlock_s2_out_${sess}_$$.tgz"
    run_py_bash "$sess" "cd '$rdir' && tar czf /tmp/itlock_s2_out.tgz ." 180
    c_to 240 download -s "$sess" /tmp/itlock_s2_out.tgz "$local_out_tgz"
    tar xzf "$local_out_tgz" -C "$ldir"
    rm -f "$local_out_tgz"
    ls -la "$ldir"
    ;;
  pullfile)
    sess="$2"; rfile="$3"; lfile="$4"; min_bytes="${5:-0}"; own "$sess"
    mkdir -p "$(dirname "$lfile")"
    part="${lfile}.part.$$"
    rm -f "$part"
    c_to 180 download -s "$sess" "$rfile" "$part"
    if [ ! -f "$part" ]; then
      echo "download missing temp file: $part" >&2
      exit 1
    fi
    psize=$(stat -f '%z' "$part" 2>/dev/null || stat -c '%s' "$part" 2>/dev/null || echo 0)
    if [ "${psize:-0}" -lt "${min_bytes:-0}" ]; then
      echo "truncated download for $lfile: got ${psize} < expected ${min_bytes}" >&2
      rm -f "$part"
      exit 1
    fi
    case "$lfile" in
      *.gz)
        if ! gzip -t "$part" 2>/dev/null; then
          echo "corrupt gzip download for $lfile" >&2
          rm -f "$part"
          exit 1
        fi
        ;;
    esac
    mv -f "$part" "$lfile"
    ;;
  pushfile)
    sess="$2"; lfile="$3"; rfile="$4"; own "$sess"
    if [ ! -f "$lfile" ]; then
      echo "pushfile: local file missing: $lfile" >&2
      exit 1
    fi
    lsize=$(stat -f '%z' "$lfile" 2>/dev/null || stat -c '%s' "$lfile" 2>/dev/null || echo -1)
    if [ "${lsize:- -1}" -lt 0 ]; then
      echo "pushfile: cannot stat local file: $lfile" >&2
      exit 1
    fi
    rdir="$(dirname "$rfile")"
    base="$(basename "$rfile")"
    up_tmp="/content/_up_${base}"
    max_tries="${COLAB_PUSHFILE_TRIES:-5}"
    retry_sleep="${COLAB_PUSHFILE_RETRY_SEC:-5}"
    up_timeout="${COLAB_PUSHFILE_UPLOAD_TIMEOUT:-300}"
    verified=0
    upload_ok=0
    exec_fail_streak=0
    for try_i in $(seq 1 "$max_tries"); do
      if [ "$upload_ok" -eq 0 ]; then
        if c_to "$up_timeout" upload -s "$sess" "$lfile" "$up_tmp"; then
          upload_ok=1
          exec_fail_streak=0
        else
          echo "WARN: pushfile upload failed for $lfile -> $rfile (try ${try_i}/${max_tries})" >&2
        fi
      fi
      if [ "$upload_ok" -eq 1 ]; then
        exec_out=$(run_py_bash "$sess" "mkdir -p '$rdir' && { [ -f '$up_tmp' ] && mv -f '$up_tmp' '$rfile' || true; } && sz=\$(stat -c '%s' '$rfile' 2>/dev/null || echo -1); echo \"PUSHFILE_SIZE=\$sz\"" 90 2>/dev/null || true)
        rsize=$(printf '%s\n' "$exec_out" | sed -n 's/^PUSHFILE_SIZE=\([-0-9][0-9]*\)$/\1/p' | tail -1)
        if [ -n "$rsize" ] && [ "$rsize" = "$lsize" ]; then
          echo "PUSHFILE_OK $rfile (${rsize} bytes, try ${try_i}/${max_tries})"
          verified=1
          break
        fi
        echo "WARN: pushfile verify failed for $rfile (try ${try_i}/${max_tries}: local=${lsize}, remote=${rsize:-?})" >&2
        if [ -n "$rsize" ]; then
          # Definite remote size mismatch/missing file -> force fresh re-upload.
          upload_ok=0
          exec_fail_streak=0
        else
          # Transient exec disconnect -> retry exec once before re-uploading a large file.
          exec_fail_streak=$((exec_fail_streak + 1))
          if [ "$exec_fail_streak" -ge 2 ]; then
            upload_ok=0
            exec_fail_streak=0
          fi
        fi
      fi
      if [ "$try_i" -lt "$max_tries" ]; then
        sleep "$retry_sleep"
      fi
    done
    if [ "$verified" -ne 1 ]; then
      echo "ERROR: pushfile failed after ${max_tries} tries for $lfile -> $rfile (local=${lsize} bytes); stopping session $sess to prevent fresh restart from zero" >&2
      stop_att=0
      stop_max="${COLAB_PUSHFILE_STOP_TRIES:-10}"
      stop_sleep="${COLAB_PUSHFILE_STOP_RETRY_SEC:-15}"
      while [ "$stop_att" -lt "$stop_max" ]; do
        stop_att=$((stop_att + 1))
        c_to 60 stop -s "$sess" || true
        sess_rc=0
        sess_out=$(c_to 45 sessions 2>/dev/null) || sess_rc=$?
        if [ "$sess_rc" -eq 0 ] && ! printf '%s\n' "$sess_out" | grep -qF "$sess"; then
          echo "PUSHFILE_ABORT_STOPPED $sess (confirmed gone after ${stop_att} attempt(s))" >&2
          break
        fi
        if [ "$stop_att" -lt "$stop_max" ]; then
          sleep "$stop_sleep"
        fi
      done
      exit 1
    fi
    ;;
  stop)
    own "$2"
    c_to 60 stop -s "$2"
    c_to 45 usage | tail -3 || true
    ;;
  balance)
    c_to 45 usage | sed -n 's/.*balance: \([0-9.]*\).*/\1/p' | head -1
    ;;
  sessions)
    c_to 45 sessions
    ;;
  ls)
    own "$2"
    c_to 45 ls -s "$2" "$3"
    ;;
  status)
    c_to 45 usage | tail -3
    c_to 45 sessions | tail -8
    ;;
  *)
    echo "usage: $0 {new|push|exec|start|poll|pull|pullfile|pushfile|stop|balance|sessions|status} ..." >&2
    exit 2
    ;;
esac
