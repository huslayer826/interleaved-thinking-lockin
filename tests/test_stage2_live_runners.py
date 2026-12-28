"""Deterministic offline unit tests for Stage-2 live runners (E2, E3, E4, Magistral, Cache)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from itlock.crossover.formats import Step
from itlock.stage2.formats_s2 import STAGE2_FORMATS, get_stage2_format
from itlock.stage2.vllm_runner import Stage2Cache

ROOT = Path(__file__).resolve().parents[1]


def _stop_pidfile(pidfile: Path, wait_sec: float = 3.0) -> None:
    """Wait briefly for a mock supervisor pidfile, stop the process and its children, and confirm exit."""
    deadline = time.time() + wait_sec
    pid: int | None = None
    while time.time() < deadline:
        if pidfile.exists():
            txt = pidfile.read_text(encoding="utf-8").strip()
            if txt.isdigit():
                pid = int(txt)
                break
        time.sleep(0.1)
    if pid is None:
        return
    subprocess.run(["pkill", "-P", str(pid)], capture_output=True, check=False)
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    exit_deadline = time.time() + 3.0
    while time.time() < exit_deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    subprocess.run(["pkill", "-9", "-P", str(pid)], capture_output=True, check=False)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    for _ in range(20):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)


def test_magistral_format_and_registry() -> None:
    assert set(STAGE2_FORMATS) >= {"gpt_oss", "olmo3", "nemotron", "phi4", "r1_llama", "magistral"}
    fmt = get_stage2_format("magistral")
    steps = [Step("Inspect ticket.", "open_incident", {"ticket_id": "S2-12345"}, '{"base_weight": 10}', "open_incident")]
    prompt = fmt.render(None, "SYS", "USER", [{"function": {"name": "open_incident"}}], steps)
    assert "[THINK]\nInspect ticket.\n[/THINK]" in prompt
    assert "[TOOL_RESULTS]" in prompt and prompt.endswith("[THINK]\n")

    parsed = fmt.parse('Reason here.[/THINK][TOOL_CALLS][{"name": "query_telemetry", "arguments": {"window_id": "w2-1"}}]</s>')
    assert parsed.ok
    assert parsed.think == "Reason here."
    assert parsed.tool == "query_telemetry"
    assert parsed.args == {"window_id": "w2-1"}
    assert parsed.native is True


def test_stage2_cache_resumes_and_separates_seeds(tmp_path: Path) -> None:
    calls: list[tuple[str, float, int]] = []

    def fake_gen(prompts: list[str], max_tokens: int, temp: float, top_p: float, seed: int) -> list[tuple[str, str, int]]:
        out = []
        for p in prompts:
            calls.append((p, temp, seed))
            out.append((f"{p}|t={temp}|s={seed}", "stop", 5))
        return out

    cache_path = tmp_path / "cache.jsonl"
    c1 = Stage2Cache(cache_path, fake_gen)
    r1 = c1(["p1", "p2"], 128, temperature=0.0, top_p=1.0, seed=0)
    r2 = c1(["p1", "p2"], 128, temperature=0.6, top_p=0.95, seed=1)
    assert len(calls) == 4
    assert r1[0][0] != r2[0][0]

    # Reload from disk and confirm 100% cache hit.
    c2 = Stage2Cache(cache_path, fake_gen)
    r3 = c2(["p1", "p2"], 128, temperature=0.0, top_p=1.0, seed=0)
    assert r3 == r1
    assert len(calls) == 4
    assert c2.reused == 2


def test_run_e3_live_offline_mock(tmp_path: Path) -> None:
    nemo_eps = ROOT / "results" / "crossover" / "test_nemotron-nano-9b-v2" / "episodes.jsonl.gz"
    assert nemo_eps.exists(), "Stage-1 Nemotron test episodes should exist in repo."
    out_dir = tmp_path / "e3_mock"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "stage2" / "run_e3_live.py"),
        "--model",
        "nemotron-nano-9b-v2",
        "--split",
        "test",
        "--limit",
        "1",
        "--studies",
        "e3_1_swap",
        "e3_2_wait",
        "e3_3_stress",
        "e3_3_sampling",
        "e3_4_cueswap",
        "--stage1-episodes",
        str(nemo_eps),
        "--sampling-per-domain",
        "1",
        "--max-steps",
        "2",
        "--offline-mock",
        "--out",
        str(out_dir),
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    assert "DONE E3 nemotron-nano-9b-v2" in res.stdout
    summary = json.loads((out_dir / "e3_summary.json").read_text(encoding="utf-8"))
    for st in ("e3_1_swap", "e3_2_wait", "e3_3_stress", "e3_3_sampling", "e3_4_cueswap"):
        assert st in summary["results"]
        assert (out_dir / f"{st}.jsonl.gz").exists()

    # Restart on the exact same output dir: every completed study must be skipped and cache reused cleanly!
    res2 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    assert "skipping already-completed e3_1_swap" in res2.stdout
    assert "skipping already-completed e3_4_cueswap" in res2.stdout
    summary2 = json.loads((out_dir / "e3_summary.json").read_text(encoding="utf-8"))
    assert summary2["results"]["e3_1_swap"]["skipped_existing"] is True
    assert summary2["results"]["e3_4_cueswap"]["skipped_existing"] is True


def test_run_e2_crossover_v2_offline_mock(tmp_path: Path) -> None:
    out_dir = tmp_path / "e2_mock"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "stage2" / "run_e2_crossover_v2.py"),
        "--model",
        "nemotron-nano-9b-v2",
        "--split",
        "dev",
        "--horizon",
        "extended_7turn",
        "--limit",
        "1",
        "--policies",
        "keep",
        "strip",
        "--results",
        "visible",
        "--max-steps",
        "2",
        "--offline-mock",
        "--out",
        str(out_dir),
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    assert "DONE E2 nemotron-nano-9b-v2" in res.stdout
    summary = json.loads((out_dir / "e2_summary.json").read_text(encoding="utf-8"))
    assert summary["horizon"] == "extended_7turn"
    assert summary["n_episodes"] == 32
    assert (out_dir / "episodes.jsonl.gz").exists()


def test_run_e4_whitebox_offline_dry_run(tmp_path: Path) -> None:
    nemo_eps = ROOT / "results" / "crossover" / "test_nemotron-nano-9b-v2" / "episodes.jsonl.gz"
    out_json = tmp_path / "e4_dry.json"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "stage2" / "run_e4_whitebox.py"),
        "--model",
        "nemotron-nano-9b-v2",
        "--episodes",
        str(nemo_eps),
        "--limit",
        "4",
        "--offline-dry-run",
        "--out",
        str(out_json),
    ]
    subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["checked_conflict_episodes"] == 4
    assert data["telemetry_span_found_rate"] == 1.0


def test_colab_supervisor_fault_injection(tmp_path: Path) -> None:
    """Verify supervisor survives failed `sessions` & missed heartbeats, guards downloads, and stops at cap."""
    import os

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    local_out = tmp_path / "local_out"
    local_out.mkdir()
    # Seed an existing valid cache.jsonl to verify truncated download never overwrites it.
    (local_out / "cache.jsonl").write_text("existing_good_line\n", encoding="utf-8")

    # Fake `colab` CLI:
    # - `usage` always succeeds (824.82)
    # - `sessions` FAILS on calls 1..3 (simulating VPN drop!) and returns live session on calls 4+
    # - `exec` FAILS on calls 1..6 (simulating >5 missed heartbeats!) -> must NOT exit early!
    # - `download` writes a truncated 3-byte file (must be rejected by size check!)
    # - `stop` records STOP_CALLED
    fake_colab = bin_dir / "colab"
    fake_colab.write_text(
        f"""#!/usr/bin/env bash
STATE="{state_dir}"
# Skip global options (--config X, -c X)
while [ "$#" -gt 0 ]; do
  case "$1" in
    --config|-c) shift 2 ;;
    *) break ;;
  esac
done
cmd="$1"; shift
case "$cmd" in
  usage)
    echo "Current balance: 824.82 compute units"
    exit 0
    ;;
  sessions)
    n=$(cat "$STATE/sess_n" 2>/dev/null || echo 0)
    n=$((n + 1)); echo "$n" > "$STATE/sess_n"
    if [ "$n" -le 3 ]; then
      echo "network error" >&2
      exit 1
    fi
    if [ -f "$STATE/stopped" ]; then
      echo "No active sessions"
    else
      echo "it-ow-l4-fake  RUNNING"
    fi
    exit 0
    ;;
  exec)
    n=$(cat "$STATE/exec_n" 2>/dev/null || echo 0)
    n=$((n + 1)); echo "$n" > "$STATE/exec_n"
    echo "exec_fail_$n" >&2
    exit 1
    ;;
  download)
    # Fail for remote log so supervisor exercises exec fallback; write truncated 3-byte file for cache.jsonl.
    src="${{@: -2:1}}"
    dst="${{@: -1}}"
    if [[ "$src" == *.log ]]; then
      exit 1
    fi
    printf "bad" > "$dst"
    exit 0
    ;;
  ls)
    exit 1
    ;;
  stop)
    echo "STOP_CALLED $*" > "$STATE/stopped"
    exit 0
    ;;
esac
""",
        encoding="utf-8",
    )
    fake_colab.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env["COLAB_LOCK_DIR"] = str(tmp_path / "cli.lock")
    env["SUPERVISOR_LOG"] = str(tmp_path / "sup.log")
    env["SUPERVISOR_PIDFILE"] = str(tmp_path / "sup.pid")

    # 1. Test truncated pullfile rejects 3-byte download and preserves existing cache.jsonl.
    r_pull = subprocess.run(
        ["bash", str(ROOT / "scripts" / "stage2" / "colab_s2.sh"), "pullfile", "it-ow-l4-fake", "/remote/cache.jsonl", str(local_out / "cache.jsonl"), "100"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert r_pull.returncode != 0
    assert (local_out / "cache.jsonl").read_text(encoding="utf-8") == "existing_good_line\n"

    # 2. Run supervisor with max_sec=16, poll_sec=1 (robust even on a busy Mac):
    #    - Survives 3 failed `sessions` calls (does NOT log SESSION_GONE!)
    #    - Survives >=5 failed `exec` heartbeats (does NOT exit code 3!)
    #    - Hits max_sec=16 and calls `colab stop -s it-ow-l4-fake` cleanly!
    r_sup = subprocess.run(
        ["bash", str(ROOT / "scripts" / "stage2" / "colab_supervisor.sh"), "it-ow-l4-fake", "e3", "/content/out/e3", str(local_out), "16", "8", "1"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert r_sup.returncode == 0
    sup_log = (tmp_path / "sup.log").read_text(encoding="utf-8")
    assert "SESSION_GONE" not in sup_log
    assert "sessions check failed" in sup_log
    assert "misses=6" in sup_log or "misses=5" in sup_log
    assert "max_seconds_reached" in sup_log
    assert (state_dir / "stopped").exists()

    # 3. Also test that 3 consecutive successful `sessions` omitting the session DOES trigger SESSION_GONE.
    fake_colab.write_text(
        fake_colab.read_text(encoding="utf-8").replace('echo "it-ow-l4-fake  RUNNING"', 'echo "No active sessions"'),
        encoding="utf-8",
    )
    (state_dir / "sess_n").write_text("10", encoding="utf-8")
    env["SUPERVISOR_LOG"] = str(tmp_path / "sup2.log")
    r_sup2 = subprocess.run(
        ["bash", str(ROOT / "scripts" / "stage2" / "colab_supervisor.sh"), "it-ow-l4-fake", "e3", "/content/out/e3", str(local_out), "30", "8", "1"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert r_sup2.returncode == 0
    sup2_log = (tmp_path / "sup2.log").read_text(encoding="utf-8")
    assert "gone_streak=1/3" in sup2_log and "gone_streak=2/3" in sup2_log and "gone_streak=3/3" in sup2_log
    assert "SESSION_GONE it-ow-l4-fake" in sup2_log


def test_colab_e3_driver_combined_setup_and_start_num(tmp_path: Path) -> None:
    """Verify driver starts at r2, launches supervisor with exact caps, and runs combined setup && venv python."""
    import os
    import time

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()

    # Fake `pmset` returning AC Power and fake `colab` recording every invocation.
    fake_pmset = bin_dir / "pmset"
    fake_pmset.write_text("#!/usr/bin/env bash\necho \"Now drawing from 'AC Power'\"\n", encoding="utf-8")
    fake_pmset.chmod(0o755)

    fake_colab = bin_dir / "colab"
    fake_colab.write_text(
        f"""#!/usr/bin/env bash
STATE="{state_dir}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --config|-c) shift 2 ;;
    --logtostderr) shift 1 ;;
    *) break ;;
  esac
done
cmd="$1"; shift
echo "CMD:$cmd $*" >> "$STATE/calls.log"
case "$cmd" in
  usage)
    echo "Current balance: 822.31 compute units"
    echo "Active assignments: 0"
    exit 0
    ;;
  new)
    touch "$STATE/allocated"
    echo "[colab] Session READY."
    exit 0
    ;;
  sessions)
    if [ -f "$STATE/allocated" ]; then
      echo "it-ow-l4-1226r2  RUNNING"
    else
      echo "No active sessions"
    fi
    exit 0
    ;;
  upload)
    stat -f '%z' "$3" 2>/dev/null > "$STATE/up_size" || stat -c '%s' "$3" > "$STATE/up_size"
    exit 0
    ;;
  exec)
    body=$(cat)
    printf '%s\n---\n' "$body" >> "$STATE/exec_stdin.log"
    if printf '%s' "$body" | grep -q "PUSHFILE_SIZE"; then
      echo "PUSHFILE_SIZE=$(cat "$STATE/up_size" 2>/dev/null || echo -1)"
    fi
    exit 0
    ;;
  stop)
    rm -f "$STATE/allocated"
    exit 0
    ;;
esac
""",
        encoding="utf-8",
    )
    fake_colab.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env["COLAB_LOCK_DIR"] = str(tmp_path / "cli.lock")
    env["E3_DRIVER_LOG"] = str(tmp_path / "drv.log")
    env["E3_DRIVER_PIDFILE"] = str(tmp_path / "drv.pid")
    env["E3_STATEFILE"] = str(tmp_path / "state.txt")
    env["SUPERVISOR_LOG"] = str(tmp_path / "sup.log")
    env["SUPERVISOR_PIDFILE"] = str(tmp_path / "sup.pid")

    cutoff = int(time.time()) + 300
    try:
        r = subprocess.run(
            ["bash", str(ROOT / "scripts" / "stage2" / "colab_e3_driver.sh"), str(cutoff), "7980", "7.7", "5", "2"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
    finally:
        _stop_pidfile(tmp_path / "sup.pid")
    assert r.returncode == 0

    drv_log = (tmp_path / "drv.log").read_text(encoding="utf-8")
    exec_log = (state_dir / "exec_stdin.log").read_text(encoding="utf-8")
    assert "session=it-ow-l4-1226r2" in drv_log
    assert "max_sec=7980 max_units=7.7" in drv_log
    assert "RUNNING colab_setup.sh" not in drv_log
    assert "bash scripts/colab_setup.sh && /content/venv/bin/python scripts/stage2/run_e3_live.py" in exec_log


def test_e4_stratified_selector_timing_gate_and_driver(tmp_path: Path) -> None:
    """Verify pre-registered E4 copy_index=0 selector (96 eps, 48 archetypes), timing gate, and E4 driver."""
    import importlib.util
    import os
    import time
    from itlock.crossover.items import build_items

    spec = importlib.util.spec_from_file_location("run_e4_whitebox", ROOT / "scripts" / "stage2" / "run_e4_whitebox.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    nemo_eps = ROOT / "results" / "crossover" / "test_nemotron-nano-9b-v2" / "episodes.jsonl.gz"
    items = {it.item_id: it for it in build_items("test")}
    sel = mod.select_e4_conflict_episodes(nemo_eps, items, copy_index=0)
    assert len(sel) == 96
    assert len({r["archetype_id"] for r in sel}) == 48
    by_dom = {}
    by_dir = {}
    for r in sel:
        by_dom[r["domain"]] = by_dom.get(r["domain"], 0) + 1
        d = f"{r['prior']}->{r['truth']}"
        by_dir[d] = by_dir.get(d, 0) + 1
    assert by_dom == {"api": 24, "code": 24, "config": 24, "database": 24}
    assert by_dir == {"x->y": 48, "y->x": 48}

    # Timing gate check: 4 eps in 260s (65s/ep) + 480s setup -> 6720s <= 9600s PASS; 4 eps in 600s -> 14880s ABORT.
    ok_fast, proj_fast = mod.check_timing_gate(260.0, 4, 96, 480.0, 9600.0)
    assert ok_fast and abs(proj_fast - 6720.0) < 1e-6
    ok_slow, proj_slow = mod.check_timing_gate(600.0, 4, 96, 480.0, 9600.0)
    assert not ok_slow and proj_slow > 9600.0

    # Fake-colab test of colab_e4_driver.sh.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    fake_pmset = bin_dir / "pmset"
    fake_pmset.write_text("#!/usr/bin/env bash\necho \"Now drawing from 'AC Power'\"\n", encoding="utf-8")
    fake_pmset.chmod(0o755)
    fake_colab = bin_dir / "colab"
    fake_colab.write_text(
        f"""#!/usr/bin/env bash
STATE="{state_dir}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --config|-c) shift 2 ;;
    --logtostderr) shift 1 ;;
    *) break ;;
  esac
done
cmd="$1"; shift
case "$cmd" in
  usage) echo "Current balance: 817.77 compute units"; echo "Active assignments: 0"; exit 0 ;;
  new) touch "$STATE/allocated"; echo "[colab] Session READY."; exit 0 ;;
  sessions) [ -f "$STATE/allocated" ] && echo "it-ow-l4-e4r1  RUNNING" || echo "No active sessions"; exit 0 ;;
  upload)
    # args: -s <sess> <lfile> <rfile>
    stat -f '%z' "$3" 2>/dev/null > "$STATE/up_size" || stat -c '%s' "$3" > "$STATE/up_size"
    exit 0 ;;
  ls|download) exit 0 ;;
  exec)
    body=$(cat)
    printf '%s\n---\n' "$body" >> "$STATE/exec_stdin.log"
    if printf '%s' "$body" | grep -q "PUSHFILE_SIZE"; then
      echo "PUSHFILE_SIZE=$(cat "$STATE/up_size" 2>/dev/null || echo -1)"
    fi
    exit 0 ;;
  stop) rm -f "$STATE/allocated"; exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fake_colab.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env["COLAB_LOCK_DIR"] = str(tmp_path / "cli.lock")
    env["E4_DRIVER_LOG"] = str(tmp_path / "e4_drv.log")
    env["E4_DRIVER_PIDFILE"] = str(tmp_path / "e4_drv.pid")
    env["E4_STATEFILE"] = str(tmp_path / "e4_state.txt")
    env["E4_LOCAL_OUT"] = str(tmp_path / "e4_out")
    env["E4_WAIT_FOR_P2"] = "0"
    env["E4_HARD_VM_OFF_EPOCH"] = str(int(time.time()) + 20000)
    env["SUPERVISOR_LOG"] = str(tmp_path / "e4_sup.log")
    env["SUPERVISOR_PIDFILE"] = str(tmp_path / "e4_sup.pid")

    try:
        r = subprocess.run(
            ["bash", str(ROOT / "scripts" / "stage2" / "colab_e4_driver.sh"), str(int(time.time()) + 300), "10500", "8.2", "5", "1"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
    finally:
        _stop_pidfile(tmp_path / "e4_sup.pid")
    assert r.returncode == 0
    drv_log = (tmp_path / "e4_drv.log").read_text(encoding="utf-8")
    exec_log = (state_dir / "exec_stdin.log").read_text(encoding="utf-8")
    assert "session=it-ow-l4-e4r1" in drv_log
    assert "max_sec=10500 max_units=8.2" in drv_log
    assert "uv pip install -q --python /content/venv/bin/python accelerate" in exec_log
    assert "run_e4_whitebox.py --model nemotron-nano-9b-v2" in exec_log
    assert "--copy-index 0 --kv-batch-size 3 --strip-batch-size 4 --timing-gate-episodes 4 --max-budget-sec 19000" in exec_log

    # Also test orphaned-VM adoption: if `new` exits 124 (timeout) YET created `it-ow-l4-e4r2` anyway,
    # AND the first `sessions` call fails before the second succeeds, the driver MUST adopt it!
    fake_colab2 = bin_dir / "colab"
    fake_colab2.write_text(
        f"""#!/usr/bin/env bash
STATE="{state_dir}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --config|-c) shift 2 ;;
    --logtostderr) shift 1 ;;
    *) break ;;
  esac
done
cmd="$1"; shift
case "$cmd" in
  usage) echo "Current balance: 817.77 compute units"; echo "Active assignments: 0"; exit 0 ;;
  new) touch "$STATE/allocated2"; exit 124 ;;
  sessions)
    if [ -f "$STATE/allocated2" ]; then
      n=$(cat "$STATE/s2_n" 2>/dev/null || echo 0)
      n=$((n + 1)); echo "$n" > "$STATE/s2_n"
      if [ "$n" -eq 1 ]; then exit 1; fi
      echo "it-ow-l4-e4r2  RUNNING"
    else
      echo "No active sessions"
    fi
    exit 0
    ;;
  upload|ls|download|exec|stop) exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fake_colab2.chmod(0o755)
    env["E4_DRIVER_LOG"] = str(tmp_path / "e4_drv2.log")
    env["E4_STATEFILE"] = str(tmp_path / "e4_state2.txt")
    env["SUPERVISOR_LOG"] = str(tmp_path / "e4_sup2.log")
    env["SUPERVISOR_PIDFILE"] = str(tmp_path / "e4_sup2.pid")
    try:
        r2 = subprocess.run(
            ["bash", str(ROOT / "scripts" / "stage2" / "colab_e4_driver.sh"), str(int(time.time()) + 300), "10500", "8.2", "5", "2"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=35,
        )
    finally:
        _stop_pidfile(tmp_path / "e4_sup2.pid")
    assert r2.returncode == 0
    drv2_log = (tmp_path / "e4_drv2.log").read_text(encoding="utf-8")
    assert "sessions check failed rc=1" in drv2_log
    assert "ALLOCATED account=ow session=it-ow-l4-e4r2" in drv2_log
    assert "SUPERVISOR_LAUNCHED" in drv2_log

    # Test COLAB_ACCOUNT=fr uses `--auth adc`, `GOOGLE_APPLICATION_CREDENTIALS`, prefix `it-fr-l4-e4r1`,
    # and enforces balance < 500 guard (confirming friend's account rather than Omar's).
    fake_colab_fr = bin_dir / "colab"
    fake_colab_fr.write_text(
        f"""#!/usr/bin/env bash
STATE="{state_dir}"
echo "ENV_CRED=${{GOOGLE_APPLICATION_CREDENTIALS:-}} ARGS=$*" >> "$STATE/fr_calls.log"
AUTH=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --auth) AUTH="$2"; shift 2 ;;
    --config|-c) shift 2 ;;
    --logtostderr) shift 1 ;;
    *) break ;;
  esac
done
[ "$AUTH" = "adc" ] || {{ echo "missing --auth adc" >&2; exit 9; }}
cmd="$1"; shift
case "$cmd" in
  usage) echo "Current balance: 365.40 compute units"; echo "Active assignments: 0"; exit 0 ;;
  new) touch "$STATE/allocated_fr"; echo "[colab] Session READY."; exit 0 ;;
  sessions) [ -f "$STATE/allocated_fr" ] && echo "it-fr-l4-e4r1  RUNNING" || echo "No active sessions"; exit 0 ;;
  upload|ls|download|exec|stop) exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fake_colab_fr.chmod(0o755)
    env_fr = dict(env)
    env_fr["COLAB_ACCOUNT"] = "fr"
    env_fr["COLAB_FR_CRED"] = "/tmp/fake_adc.json"
    env_fr["E4_DRIVER_LOG"] = str(tmp_path / "e4_drv_fr.log")
    env_fr["E4_STATEFILE"] = str(tmp_path / "e4_state_fr.txt")
    env_fr["SUPERVISOR_LOG"] = str(tmp_path / "e4_sup_fr.log")
    env_fr["SUPERVISOR_PIDFILE"] = str(tmp_path / "e4_sup_fr.pid")
    try:
        r_fr = subprocess.run(
            ["bash", str(ROOT / "scripts" / "stage2" / "colab_e4_driver.sh"), str(int(time.time()) + 300), "10500", "8.2", "5", "1"],
            cwd=ROOT,
            env=env_fr,
            capture_output=True,
            text=True,
            timeout=30,
        )
    finally:
        _stop_pidfile(tmp_path / "e4_sup_fr.pid")
    assert r_fr.returncode == 0
    fr_calls = (state_dir / "fr_calls.log").read_text(encoding="utf-8")
    fr_log = (tmp_path / "e4_drv_fr.log").read_text(encoding="utf-8")
    assert "ENV_CRED=/tmp/fake_adc.json" in fr_calls
    assert "--auth adc" in fr_calls
    assert "ACCOUNT_VERIFIED account=fr gpu_order='L4' balance=365.40" in fr_log
    assert "ALLOCATED account=fr session=it-fr-l4-e4r1" in fr_log


def test_colab_e4_driver_a100_adopt_and_stop(tmp_path: Path) -> None:
    """Verify A100+L4 E4 driver adopts timed-out it-fr-a100-e4r11, sets max_units=28, and stops on start fail."""
    import os
    import time

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    (bin_dir / "pmset").write_text("#!/usr/bin/env bash\necho \"Now drawing from 'AC Power'\"\n", encoding="utf-8")
    (bin_dir / "pmset").chmod(0o755)
    fc = bin_dir / "colab"
    fc.write_text(
        f"""#!/usr/bin/env bash
STATE="{state}"
while [ "$#" -gt 0 ]; do
  case "$1" in --auth|--config|-c) shift 2 ;; --logtostderr) shift 1 ;; *) break ;; esac
done
cmd="$1"; shift
case "$cmd" in
  usage) echo "Current balance: 363.39 compute units"; echo "Active assignments: 0"; exit 0 ;;
  new) touch "$STATE/a100_live"; exit 124 ;;
  sessions)
    if [ -f "$STATE/a100_live" ]; then
      n=$(cat "$STATE/sn" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$STATE/sn"
      [ "$n" -eq 1 ] && exit 1
      echo "it-fr-a100-e4r11  RUNNING"
    else
      echo "No active sessions"
    fi
    exit 0 ;;
  upload) exit 0 ;;
  exec)
    body=$(cat)
    if echo "$body" | grep -q "STARTED_REMOTE_PID"; then exit 1; fi
    exit 0 ;;
  stop) echo "STOPPED:$*" > "$STATE/stopped"; rm -f "$STATE/a100_live"; exit 0 ;;
  *) exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fc.chmod(0o755)

    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        COLAB_LOCK_DIR=str(tmp_path / "cli.lock"),
        COLAB_ACCOUNT="fr",
        COLAB_FR_CRED="/tmp/fake_adc.json",
        E4_GPU_ORDER="A100 L4",
        E4_LOCAL_OUT=str(tmp_path / "e4_a100_out"),
        E4_WAIT_GATE="0",
        E4_HARD_VM_OFF_EPOCH=str(int(time.time()) + 20000),
        E4_DRIVER_LOG=str(tmp_path / "drv_a100.log"),
        E4_DRIVER_PIDFILE=str(tmp_path / "drv_a100.pid"),
        E4_STATEFILE=str(tmp_path / "st_a100.txt"),
        SUPERVISOR_LOG=str(tmp_path / "sup_a100.log"),
        SUPERVISOR_PIDFILE=str(tmp_path / "sup_a100.pid"),
    )
    try:
        r = subprocess.run(
            ["bash", str(ROOT / "scripts" / "stage2" / "colab_e4_driver.sh"), str(int(time.time()) + 300), "10500", "8.2", "1", "11"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
        )
    finally:
        _stop_pidfile(tmp_path / "sup_a100.pid")
    assert r.returncode == 0
    log1 = (tmp_path / "drv_a100.log").read_text(encoding="utf-8")
    assert "TRY_11 requesting A100 account=fr session=it-fr-a100-e4r11" in log1
    assert "sessions check failed rc=1" in log1
    assert "ALLOCATED account=fr session=it-fr-a100-e4r11" in log1
    assert "max_sec=10500 max_units=28" in log1
    assert (state / "stopped").exists() and "it-fr-a100-e4r11" in (state / "stopped").read_text(encoding="utf-8")


def test_colab_e2_driver_a100_resume_and_smoke(tmp_path: Path) -> None:
    """Verify E2 driver sets A100 cap=28, isolates smoke dir/tag, logs GPU ledger, uses chunk=256, and uploads cache on resume."""
    import os
    import time

    # 1. Verify --min-submitted-pp 90.0 smoke gate fails (exit 2) when mock doesn't reach submission.
    r_gate = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "stage2" / "run_e2_crossover_v2.py"),
            "--model",
            "nemotron-nano-9b-v2",
            "--split",
            "dev",
            "--horizon",
            "extended_7turn",
            "--copies",
            "1",
            "--limit",
            "1",
            "--policies",
            "keep",
            "--results",
            "visible",
            "--max-steps",
            "2",
            "--cache-chunk",
            "256",
            "--min-submitted-pp",
            "90.0",
            "--offline-mock",
            "--out",
            str(tmp_path / "smoke_fail"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_gate.returncode == 2
    assert "FAIL_SMOKE_GATE" in r_gate.stdout
    assert "calls/s" in r_gate.stdout and "tok/s" in r_gate.stdout

    # 2. Fake-colab test of colab_e2_driver.sh (fresh with isolated smoke gate, then resume with cache.jsonl).
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    local_out = tmp_path / "e2_out"
    local_out.mkdir()
    (bin_dir / "pmset").write_text("#!/usr/bin/env bash\necho \"Now drawing from 'AC Power'\"\n", encoding="utf-8")
    (bin_dir / "pmset").chmod(0o755)
    fc = bin_dir / "colab"
    fc.write_text(
        f"""#!/usr/bin/env bash
STATE="{state}"
while [ "$#" -gt 0 ]; do
  case "$1" in --auth|--config|-c) shift 2 ;; --logtostderr) shift 1 ;; *) break ;; esac
done
cmd="$1"; shift
echo "CMD:$cmd $*" >> "$STATE/calls.log"
case "$cmd" in
  usage) echo "Current balance: 363.39 compute units"; echo "Active assignments: 0"; exit 0 ;;
  new) touch "$STATE/live"; echo "[colab] Session READY."; exit 0 ;;
  sessions) [ -f "$STATE/live" ] && echo "it-fr-a100-e2r1  RUNNING" || echo "No active sessions"; exit 0 ;;
  upload)
    # args: -s <sess> <lfile> <rfile>
    stat -f '%z' "$3" 2>/dev/null > "$STATE/up_size" || stat -c '%s' "$3" > "$STATE/up_size"
    exit 0 ;;
  ls|download) exit 0 ;;
  exec)
    body=$(cat)
    printf '%s\n---\n' "$body" >> "$STATE/exec_stdin.log"
    if printf '%s' "$body" | grep -q "PUSHFILE_SIZE"; then
      echo "PUSHFILE_SIZE=$(cat "$STATE/up_size" 2>/dev/null || echo -1)"
    fi
    exit 0 ;;
  stop) rm -f "$STATE/live"; exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fc.chmod(0o755)

    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        COLAB_LOCK_DIR=str(tmp_path / "cli.lock"),
        COLAB_ACCOUNT="fr",
        COLAB_FR_CRED="/tmp/fake_adc.json",
        E2_GPU_ORDER="A100 L4",
        E2_MODEL="gpt-oss-20b",
        E2_HORIZON="extended_7turn",
        E2_LOCAL_OUT=str(local_out),
        E2_HARD_VM_OFF_EPOCH=str(int(time.time()) + 20000),
        E2_DRIVER_LOG=str(tmp_path / "e2_drv1.log"),
        E2_DRIVER_PIDFILE=str(tmp_path / "e2_drv1.pid"),
        E2_STATEFILE=str(tmp_path / "e2_st1.txt"),
        SUPERVISOR_LOG=str(tmp_path / "e2_sup1.log"),
        SUPERVISOR_PIDFILE=str(tmp_path / "e2_sup1.pid"),
    )
    try:
        r1 = subprocess.run(
            ["bash", str(ROOT / "scripts" / "stage2" / "colab_e2_driver.sh"), str(int(time.time()) + 300), "10500", "8.2", "1", "1"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=35,
        )
    finally:
        _stop_pidfile(tmp_path / "e2_sup1.pid")
    assert r1.returncode == 0
    log1 = (tmp_path / "e2_drv1.log").read_text(encoding="utf-8")
    exec1 = (state / "exec_stdin.log").read_text(encoding="utf-8")
    hist1 = (local_out / "session_history.jsonl").read_text(encoding="utf-8")
    assert "ALLOCATED account=fr session=it-fr-a100-e2r1 gpu_type=A100-40GB" in log1
    assert "max_sec=10500 max_units=28.00" in log1
    assert "--limit 1 --policies keep strip --results visible notes" in exec1
    assert "--min-submitted-pp 75.0 --out /content/out/e2_gpt-oss-20b_extended_7turn_smoke" in exec1
    assert "tail -n 40 /content/out/e2_gpt-oss-20b_extended_7turn_smoke/e2_gpt-oss-20b_extended_7turn_smoke.log" in exec1
    assert "--cache-chunk 256" in exec1
    assert '"gpu_type": "A100-40GB"' in hist1

    # Resume run: pre-existing cache.jsonl is uploaded and smoke check is skipped.
    (local_out / "cache.jsonl").write_text('["k","t","stop",1]\n', encoding="utf-8")
    (state / "exec_stdin.log").write_text("", encoding="utf-8")
    (state / "live").unlink(missing_ok=True)
    env["E2_DRIVER_LOG"] = str(tmp_path / "e2_drv2.log")
    env["SUPERVISOR_LOG"] = str(tmp_path / "e2_sup2.log")
    env["SUPERVISOR_PIDFILE"] = str(tmp_path / "e2_sup2.pid")
    try:
        r2 = subprocess.run(
            ["bash", str(ROOT / "scripts" / "stage2" / "colab_e2_driver.sh"), str(int(time.time()) + 300), "10500", "8.2", "1", "1"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=35,
        )
    finally:
        _stop_pidfile(tmp_path / "e2_sup2.pid")
    assert r2.returncode == 0
    log2 = (tmp_path / "e2_drv2.log").read_text(encoding="utf-8")
    exec2 = (state / "exec_stdin.log").read_text(encoding="utf-8")
    assert "UPLOADING resume file cache.jsonl (1 rows)" in log2
    assert "--min-submitted-pp 75.0" not in exec2
    assert "run_e2_crossover_v2.py --model gpt-oss-20b --split test --horizon extended_7turn" in exec2


def test_colab_e2_multi_session_stop_on_error_and_cap_resume(tmp_path: Path) -> None:
    """Verify multi-session E2 stops on non-zero EXIT 2, resumes on max_seconds_reached, and charges cap on unreadable end_bal."""
    import os
    import time

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "pmset").write_text("#!/usr/bin/env bash\necho \"Now drawing from 'AC Power'\"\n", encoding="utf-8")
    (bin_dir / "pmset").chmod(0o755)

    # Case A: Remote job ends with EXIT 2 (smoke gate failure) -> MUST stop after 1 session, NEVER request session 2!
    state_a = tmp_path / "state_a"
    state_a.mkdir()
    out_a = tmp_path / "out_a"
    out_a.mkdir()
    sup_dir_a = tmp_path / "sup_a"
    sup_dir_a.mkdir()
    fc = bin_dir / "colab"
    fc.write_text(
        f"""#!/usr/bin/env bash
STATE="{state_a}"
while [ "$#" -gt 0 ]; do
  case "$1" in --auth|--config|-c) shift 2 ;; --logtostderr) shift 1 ;; *) break ;; esac
done
cmd="$1"; shift
echo "CMD:$cmd $*" >> "$STATE/calls.log"
case "$cmd" in
  usage)
    echo "Current balance: 363.39 compute units"
    if [ -f "$STATE/live" ]; then echo "Active assignments: 1"; else echo "Active assignments: 0"; fi
    exit 0 ;;
  new)
    n=$(cat "$STATE/new_n" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$STATE/new_n"
    echo "it-fr-l4-e2r$n" > "$STATE/live"
    echo "[colab] Session READY."; exit 0 ;;
  sessions)
    [ -f "$STATE/live" ] && echo "$(cat "$STATE/live")  RUNNING" || echo "No active sessions"
    exit 0 ;;
  download)
    # args: -s <sess> <rfile> <lfile>
    rfile="$3"; lfile="$4"
    case "$rfile" in
      *.log) printf '=== E2 SMOKE FAILED (rc=2) tail -n 40 ===\\nFAIL_SMOKE_GATE\\nEXIT 2\\n' > "$lfile" ;;
      *) exit 1 ;;
    esac
    exit 0 ;;
  ls) echo ""; exit 0 ;;
  upload|exec) exit 0 ;;
  stop) rm -f "$STATE/live"; exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fc.chmod(0o755)
    env_a = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        COLAB_LOCK_DIR=str(tmp_path / "cli_a.lock"),
        COLAB_ACCOUNT="fr",
        COLAB_FR_CRED="/tmp/fake_adc.json",
        E2_GPU_ORDER="L4",
        E2_MODEL="gpt-oss-20b",
        E2_HORIZON="extended_7turn",
        E2_LOCAL_OUT=str(out_a),
        E2_HARD_VM_OFF_EPOCH=str(int(time.time()) + 20000),
        E2_DRIVER_LOG=str(tmp_path / "drv_a.log"),
        E2_DRIVER_PIDFILE=str(tmp_path / "drv_a.pid"),
        E2_STATEFILE=str(tmp_path / "st_a.txt"),
        SUPERVISOR_LOG_DIR=str(sup_dir_a),
        E2_MULTI_SESSION="1",
        E2_SUP_POLL_SEC="1",
        E2_SUP_WAIT_POLL_SEC="1",
    )
    ra = subprocess.run(
        ["bash", str(ROOT / "scripts" / "stage2" / "colab_e2_driver.sh"), str(int(time.time()) + 120), "60", "8.2", "1", "1"],
        cwd=ROOT,
        env=env_a,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert ra.returncode == 1
    assert (state_a / "new_n").read_text().strip() == "1"
    log_a = (tmp_path / "drv_a.log").read_text(encoding="utf-8")
    assert "outcome=STOP_ERROR detail=nonzero_exit_2" in log_a
    assert "STOPPED_ON_SESSION_ERROR" in log_a

    # Case B: Session 1 hits max_seconds_reached AND end balance fails to read -> charges full session cap (8.2)
    # and resumes automatically to Session 2 (which completes cleanly!).
    state_b = tmp_path / "state_b"
    state_b.mkdir()
    out_b = tmp_path / "out_b"
    out_b.mkdir()
    sup_dir_b = tmp_path / "sup_b"
    sup_dir_b.mkdir()
    fc.write_text(
        f"""#!/usr/bin/env bash
STATE="{state_b}"
while [ "$#" -gt 0 ]; do
  case "$1" in --auth|--config|-c) shift 2 ;; --logtostderr) shift 1 ;; *) break ;; esac
done
cmd="$1"; shift
case "$cmd" in
  usage)
    fb=$(cat "$STATE/fail_bal_rem" 2>/dev/null || echo 0)
    if [ "$fb" -gt 0 ]; then
      echo $((fb - 1)) > "$STATE/fail_bal_rem"
      exit 1
    fi
    echo "Current balance: 363.39 compute units"
    if [ -f "$STATE/live" ]; then echo "Active assignments: 1"; else echo "Active assignments: 0"; fi
    exit 0 ;;
  new)
    n=$(cat "$STATE/new_n" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$STATE/new_n"
    echo "it-fr-l4-e2r$n" > "$STATE/live"
    echo "[colab] Session READY."; exit 0 ;;
  sessions)
    [ -f "$STATE/live" ] && echo "$(cat "$STATE/live")  RUNNING" || echo "No active sessions"
    exit 0 ;;
  download)
    rfile="$3"; lfile="$4"
    n=$(cat "$STATE/new_n" 2>/dev/null || echo 1)
    case "$rfile" in
      *.log)
        if [ "$n" -eq 1 ]; then
          printf '[E2] running turn 1...\\n' > "$lfile"
        else
          printf '[E2] DONE\\nEXIT 0\\n' > "$lfile"
        fi
        ;;
      *e2_summary.json)
        [ "$n" -ge 2 ] && printf '{{"ok":true}}\\n' > "$lfile" || exit 1
        ;;
      *episodes.jsonl.gz)
        if [ "$n" -ge 2 ]; then
          python3 -c 'import gzip, sys; gzip.open(sys.argv[1], "wt").write("{{}}\\n")' "$lfile"
        else
          exit 1
        fi
        ;;
      *) exit 1 ;;
    esac
    exit 0 ;;
  ls)
    n=$(cat "$STATE/new_n" 2>/dev/null || echo 1)
    if [ "$n" -ge 2 ]; then printf 'e2_summary.json\\nepisodes.jsonl.gz\\n'; else echo ""; fi
    exit 0 ;;
  upload|exec) exit 0 ;;
  stop)
    n=$(cat "$STATE/new_n" 2>/dev/null || echo 1)
    if [ "$n" -eq 1 ]; then echo 3 > "$STATE/fail_bal_rem"; fi
    rm -f "$STATE/live"
    exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fc.chmod(0o755)
    env_b = dict(
        env_a,
        E2_LOCAL_OUT=str(out_b),
        E2_DRIVER_LOG=str(tmp_path / "drv_b.log"),
        E2_DRIVER_PIDFILE=str(tmp_path / "drv_b.pid"),
        E2_STATEFILE=str(tmp_path / "st_b.txt"),
        SUPERVISOR_LOG_DIR=str(sup_dir_b),
        E2_MAX_SESSIONS="3",
        E2_MAX_TOTAL_UNITS="36",
        E2_MIN_EFF_SEC="4",
    )
    # Give max_sec=4 so Session 1 hits max_seconds_reached cleanly and resumes to Session 2!
    rb = subprocess.run(
        ["bash", str(ROOT / "scripts" / "stage2" / "colab_e2_driver.sh"), str(int(time.time()) + 120), "4", "8.2", "1", "1"],
        cwd=ROOT,
        env=env_b,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert rb.returncode == 0
    assert (state_b / "new_n").read_text().strip() == "2"
    hist_b = [json.loads(line) for line in (out_b / "session_history.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    end_rows = [r for r in hist_b if r["event"] == "end"]
    assert len(end_rows) == 2
    assert end_rows[0]["outcome"] == "CONTINUE"
    assert abs(float(end_rows[0]["units_used"]) - 8.2) < 1e-6  # Unreadable end_bal charged full session cap!
    assert end_rows[1]["outcome"] == "COMPLETE"


def test_colab_stop_retry_until_confirmed_gone(tmp_path: Path) -> None:
    """Verify both colab_supervisor.sh and colab_e2_driver.sh retry failing `stop` until `sessions` confirms VM is gone."""
    import os
    import time

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "pmset").write_text("#!/usr/bin/env bash\necho \"Now drawing from 'AC Power'\"\n", encoding="utf-8")
    (bin_dir / "pmset").chmod(0o755)

    # Part 1: colab_supervisor.sh hits max_sec, `stop` fails 3 times while VM stays in `sessions`, succeeds on attempt 4.
    st1 = tmp_path / "st1"
    st1.mkdir()
    (st1 / "live").write_text("it-fr-a100-stoptest\n", encoding="utf-8")
    out1 = tmp_path / "out1"
    out1.mkdir()
    fc = bin_dir / "colab"
    fc.write_text(
        f"""#!/usr/bin/env bash
STATE="{st1}"
while [ "$#" -gt 0 ]; do
  case "$1" in --auth|--config|-c) shift 2 ;; --logtostderr) shift 1 ;; *) break ;; esac
done
cmd="$1"; shift
case "$cmd" in
  usage) echo "Current balance: 363.39 compute units"; echo "Active assignments: 1"; exit 0 ;;
  sessions)
    [ -f "$STATE/live" ] && echo "it-fr-a100-stoptest  RUNNING" || echo "No active sessions"
    exit 0 ;;
  download)
    rfile="$3"; lfile="$4"
    case "$rfile" in
      *.log) printf '[E2] working\\n' > "$lfile" ;;
      *) exit 1 ;;
    esac
    exit 0 ;;
  ls|exec) exit 0 ;;
  stop)
    n=$(cat "$STATE/stop_n" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$STATE/stop_n"
    if [ "$n" -lt 4 ]; then
      echo "network error on stop attempt $n" >&2
      exit 1
    fi
    rm -f "$STATE/live"
    exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fc.chmod(0o755)
    env1 = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        COLAB_LOCK_DIR=str(tmp_path / "cli_1.lock"),
        COLAB_ACCOUNT="fr",
        COLAB_FR_CRED="/tmp/fake_adc.json",
        SUPERVISOR_LOG=str(tmp_path / "sup1.log"),
        SUPERVISOR_PIDFILE=str(tmp_path / "sup1.pid"),
        SUPERVISOR_STOP_RETRY_SEC="1",
        SUPERVISOR_STOP_RETRY_MAX_SEC="25",
    )
    r1 = subprocess.run(
        ["bash", str(ROOT / "scripts" / "stage2" / "colab_supervisor.sh"), "it-fr-a100-stoptest", "e2", "/content/out/e2", str(out1), "2", "28", "1"],
        cwd=ROOT,
        env=env1,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert r1.returncode == 0
    assert (st1 / "stop_n").read_text().strip() == "4"
    sup1_log = (tmp_path / "sup1.log").read_text(encoding="utf-8")
    assert "stop not yet confirmed for it-fr-a100-stoptest (attempt=1" in sup1_log
    assert "stop not yet confirmed for it-fr-a100-stoptest (attempt=3" in sup1_log
    assert "STOPPED it-fr-a100-stoptest (confirmed gone after 4 attempt(s))" in sup1_log

    # Part 2: colab_e2_driver.sh fails to start 3x -> keeps supervisor alive and retries `stop` 4x until confirmed gone!
    st2 = tmp_path / "st2"
    st2.mkdir()
    out2 = tmp_path / "out2"
    out2.mkdir()
    sup_dir2 = tmp_path / "sup2"
    sup_dir2.mkdir()
    fc.write_text(
        f"""#!/usr/bin/env bash
STATE="{st2}"
while [ "$#" -gt 0 ]; do
  case "$1" in --auth|--config|-c) shift 2 ;; --logtostderr) shift 1 ;; *) break ;; esac
done
cmd="$1"; shift
case "$cmd" in
  usage)
    echo "Current balance: 363.39 compute units"
    if [ -f "$STATE/live" ]; then echo "Active assignments: 1"; else echo "Active assignments: 0"; fi
    exit 0 ;;
  new) touch "$STATE/live"; echo "[colab] Session READY."; exit 0 ;;
  sessions)
    [ -f "$STATE/live" ] && echo "it-fr-a100-e2r1  RUNNING" || echo "No active sessions"
    exit 0 ;;
  upload|ls|download) exit 0 ;;
  exec)
    body=$(cat)
    if echo "$body" | grep -q "STARTED_REMOTE_PID"; then exit 1; fi
    exit 0 ;;
  stop)
    n=$(cat "$STATE/stop_n" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$STATE/stop_n"
    if [ "$n" -lt 4 ]; then
      echo "transient stop failure $n" >&2
      exit 1
    fi
    rm -f "$STATE/live"
    exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fc.chmod(0o755)
    env2 = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        COLAB_LOCK_DIR=str(tmp_path / "cli_2.lock"),
        COLAB_ACCOUNT="fr",
        COLAB_FR_CRED="/tmp/fake_adc.json",
        E2_GPU_ORDER="A100",
        E2_MODEL="gpt-oss-20b",
        E2_HORIZON="extended_7turn",
        E2_LOCAL_OUT=str(out2),
        E2_HARD_VM_OFF_EPOCH=str(int(time.time()) + 20000),
        E2_DRIVER_LOG=str(tmp_path / "drv2.log"),
        E2_DRIVER_PIDFILE=str(tmp_path / "drv2.pid"),
        E2_STATEFILE=str(tmp_path / "st2.txt"),
        SUPERVISOR_LOG_DIR=str(sup_dir2),
        E2_SUP_POLL_SEC="60",
        E2_STOP_RETRY_SEC="1",
        E2_MIN_EFF_SEC="30",
    )
    try:
        r2 = subprocess.run(
            ["bash", str(ROOT / "scripts" / "stage2" / "colab_e2_driver.sh"), str(int(time.time()) + 120), "30", "8.2", "1", "1"],
            cwd=ROOT,
            env=env2,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        _stop_pidfile(sup_dir2 / "supervisor_it-fr-a100-e2r1.pid", wait_sec=0.5)
    assert r2.returncode == 1
    assert (st2 / "stop_n").read_text().strip() == "4"
    drv2_log = (tmp_path / "drv2.log").read_text(encoding="utf-8")
    assert "start-failure stop not yet confirmed for it-fr-a100-e2r1 (attempt=1" in drv2_log
    assert "start-failure stop not yet confirmed for it-fr-a100-e2r1 (attempt=3" in drv2_log
    assert "CONFIRMED_STOPPED it-fr-a100-e2r1 after start failure (4 attempt(s))" in drv2_log


def test_colab_e4_multi_session_cap_resume_and_stop_on_gate_abort(tmp_path: Path) -> None:
    """Verify E4 multi-session stops on timing-gate EXIT 2 and auto-resumes Session 2 on max_seconds_reached."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "pmset").write_text("#!/usr/bin/env bash\necho \"Now drawing from 'AC Power'\"\n", encoding="utf-8")
    (bin_dir / "pmset").chmod(0o755)
    fc = bin_dir / "colab"

    # Case A: Session 1 exits with EXIT 2 (timing gate abort) -> MUST NOT request session 2!
    st_a = tmp_path / "st_a"
    st_a.mkdir()
    out_a = tmp_path / "out_a"
    out_a.mkdir()
    sup_a = tmp_path / "sup_a"
    sup_a.mkdir()
    fc.write_text(
        f"""#!/usr/bin/env bash
STATE="{st_a}"
while [ "$#" -gt 0 ]; do
  case "$1" in --auth|--config|-c) shift 2 ;; --logtostderr) shift 1 ;; *) break ;; esac
done
cmd="$1"; shift
case "$cmd" in
  usage)
    echo "Current balance: 809.10 compute units"
    [ -f "$STATE/live" ] && echo "Active assignments: 1" || echo "Active assignments: 0"
    exit 0 ;;
  new)
    n=$(cat "$STATE/new_n" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$STATE/new_n"
    echo "it-ow-l4-e4r$((124+n))" > "$STATE/live"
    echo "[colab] Session READY."; exit 0 ;;
  sessions) [ -f "$STATE/live" ] && echo "$(cat "$STATE/live")  RUNNING" || echo "No active sessions"; exit 0 ;;
  download)
    rfile="$3"; lfile="$4"
    case "$rfile" in
      *.log) printf '[E4] TIMING_GATE ABORT\\nEXIT 2\\n' > "$lfile" ;;
      *) exit 1 ;;
    esac
    exit 0 ;;
  ls) echo ""; exit 0 ;;
  upload|exec) exit 0 ;;
  stop) rm -f "$STATE/live"; exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fc.chmod(0o755)
    env_a = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        COLAB_LOCK_DIR=str(tmp_path / "cli_a.lock"),
        COLAB_ACCOUNT="ow",
        E4_GPU_ORDER="L4",
        E4_WAIT_GATE="0",
        E4_LOCAL_OUT=str(out_a),
        E4_MULTI_SESSION="1",
        E4_MAX_SESSIONS="2",
        E4_MAX_TOTAL_UNITS="16.0",
        E4_MAX_UNITS_L4="8.0",
        E4_HARD_VM_OFF_EPOCH=str(int(time.time()) + 20000),
        E4_DRIVER_LOG=str(tmp_path / "e4_a.log"),
        E4_DRIVER_PIDFILE=str(tmp_path / "e4_a.pid"),
        E4_STATEFILE=str(tmp_path / "e4_st_a.txt"),
        SUPERVISOR_LOG_DIR=str(sup_a),
        E4_SUP_POLL_SEC="1",
        E4_SUP_WAIT_POLL_SEC="1",
    )
    ra = subprocess.run(
        ["bash", str(ROOT / "scripts" / "stage2" / "colab_e4_driver.sh"), str(int(time.time()) + 120), "60", "8.0", "1", "125"],
        cwd=ROOT,
        env=env_a,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert ra.returncode == 1
    assert (st_a / "new_n").read_text().strip() == "1"
    log_a = (tmp_path / "e4_a.log").read_text(encoding="utf-8")
    assert "outcome=STOP_ERROR detail=nonzero_exit_2" in log_a
    assert "STOPPED_ON_SESSION_ERROR" in log_a

    # Case B: Session 1 hits max_seconds_reached (with saved e4_records.jsonl) -> resumes Session 2 and completes!
    st_b = tmp_path / "st_b"
    st_b.mkdir()
    out_b = tmp_path / "out_b"
    out_b.mkdir()
    (out_b / "e4_records.jsonl").write_text('{"item_id":"x"}\n', encoding="utf-8")
    sup_b = tmp_path / "sup_b"
    sup_b.mkdir()
    fc.write_text(
        f"""#!/usr/bin/env bash
STATE="{st_b}"
while [ "$#" -gt 0 ]; do
  case "$1" in --auth|--config|-c) shift 2 ;; --logtostderr) shift 1 ;; *) break ;; esac
done
cmd="$1"; shift
case "$cmd" in
  usage)
    echo "Current balance: 809.10 compute units"
    [ -f "$STATE/live" ] && echo "Active assignments: 1" || echo "Active assignments: 0"
    exit 0 ;;
  new)
    n=$(cat "$STATE/new_n" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$STATE/new_n"
    echo "it-ow-l4-e4r$((124+n))" > "$STATE/live"
    echo "[colab] Session READY."; exit 0 ;;
  sessions) [ -f "$STATE/live" ] && echo "$(cat "$STATE/live")  RUNNING" || echo "No active sessions"; exit 0 ;;
  download)
    rfile="$3"; lfile="$4"
    n=$(cat "$STATE/new_n" 2>/dev/null || echo 1)
    case "$rfile" in
      *.log) [ "$n" -eq 1 ] && printf '[E4] running\\n' > "$lfile" || printf 'DONE E4\\nEXIT 0\\n' > "$lfile" ;;
      *e4_summary.json) [ "$n" -ge 2 ] && printf '{{"ok":true}}\\n' > "$lfile" || exit 1 ;;
      *) exit 1 ;;
    esac
    exit 0 ;;
  ls)
    n=$(cat "$STATE/new_n" 2>/dev/null || echo 1)
    [ "$n" -ge 2 ] && printf 'e4_summary.json\\n' || echo ""
    exit 0 ;;
  upload)
    stat -f '%z' "$3" 2>/dev/null > "$STATE/up_size" || stat -c '%s' "$3" > "$STATE/up_size"
    exit 0 ;;
  exec)
    body=$(cat)
    if printf '%s' "$body" | grep -q "PUSHFILE_SIZE"; then
      echo "PUSHFILE_SIZE=$(cat "$STATE/up_size" 2>/dev/null || echo -1)"
    fi
    exit 0 ;;
  stop) rm -f "$STATE/live"; exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fc.chmod(0o755)
    env_b = dict(
        env_a,
        COLAB_LOCK_DIR=str(tmp_path / "cli_b.lock"),
        E4_LOCAL_OUT=str(out_b),
        E4_DRIVER_LOG=str(tmp_path / "e4_b.log"),
        E4_DRIVER_PIDFILE=str(tmp_path / "e4_b.pid"),
        E4_STATEFILE=str(tmp_path / "e4_st_b.txt"),
        SUPERVISOR_LOG_DIR=str(sup_b),
        E4_MIN_EFF_SEC="4",
    )
    rb = subprocess.run(
        ["bash", str(ROOT / "scripts" / "stage2" / "colab_e4_driver.sh"), str(int(time.time()) + 120), "4", "8.0", "1", "125"],
        cwd=ROOT,
        env=env_b,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert rb.returncode == 0
    assert (st_b / "new_n").read_text().strip() == "2"
    log_b = (tmp_path / "e4_b.log").read_text(encoding="utf-8")
    assert "UPLOADING resume file e4_records.jsonl (1 rows)" in log_b
    assert "PUSHFILE_OK" in log_b
    assert "E4_COMPLETE" in log_b


def test_colab_e3_nemotron_driver_and_chunk_logging(tmp_path: Path) -> None:
    """Verify run_e3_live.py chunk logging/cache-only resume and colab_e3_nemotron_driver.sh multi-session/Paper-2 guards."""
    nemo_eps = ROOT / "results" / "crossover" / "test_nemotron-nano-9b-v2" / "episodes.jsonl.gz"
    assert nemo_eps.exists()

    # 1. Verify --cache-chunk logging (calls/s + tok/s) and cache-only resume preserving full e3_summary.json metrics.
    out_live1 = tmp_path / "e3_live1"
    r_live1 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "stage2" / "run_e3_live.py"),
            "--model",
            "nemotron-nano-9b-v2",
            "--split",
            "test",
            "--limit",
            "1",
            "--studies",
            "e3_1_swap",
            "e3_4_cueswap",
            "--stage1-episodes",
            str(nemo_eps),
            "--cache-chunk",
            "4",
            "--max-steps",
            "2",
            "--offline-mock",
            "--out",
            str(out_live1),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[E3] chunk " in r_live1.stdout
    assert "calls/s" in r_live1.stdout and "tok/s" in r_live1.stdout

    # Copy ONLY cache.jsonl into a fresh output dir (never .jsonl.gz!) and verify instant replay with full metrics.
    out_live2 = tmp_path / "e3_live2"
    out_live2.mkdir()
    (out_live2 / "cache.jsonl").write_bytes((out_live1 / "cache.jsonl").read_bytes())
    r_live2 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "stage2" / "run_e3_live.py"),
            "--model",
            "nemotron-nano-9b-v2",
            "--split",
            "test",
            "--limit",
            "1",
            "--studies",
            "e3_1_swap",
            "e3_4_cueswap",
            "--stage1-episodes",
            str(nemo_eps),
            "--cache-chunk",
            "4",
            "--max-steps",
            "2",
            "--offline-mock",
            "--out",
            str(out_live2),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[E3] chunk " not in r_live2.stdout
    s2 = json.loads((out_live2 / "e3_summary.json").read_text(encoding="utf-8"))
    assert s2["reused_generations"] > 0
    assert "skipped_existing" not in s2["results"]["e3_1_swap"]
    assert "skipped_existing" not in s2["results"]["e3_4_cueswap"]
    assert "n_rows" in s2["results"]["e3_1_swap"]
    assert "by_domain" in s2["results"]["e3_4_cueswap"]

    # 2. Fake-colab tests for colab_e3_nemotron_driver.sh.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "pmset").write_text("#!/usr/bin/env bash\necho \"Now drawing from 'AC Power'\"\n", encoding="utf-8")
    (bin_dir / "pmset").chmod(0o755)
    fc = bin_dir / "colab"

    # Case A: Paper 2 running -> yields immediately before any GPU request.
    st_p2 = tmp_path / "st_p2"
    st_p2.mkdir()
    p2_flag = tmp_path / "paper2_active.flag"
    p2_flag.write_text("1", encoding="utf-8")
    fc.write_text(
        f"""#!/usr/bin/env bash
STATE="{st_p2}"
while [ "$#" -gt 0 ]; do
  case "$1" in --auth|--config|-c) shift 2 ;; --logtostderr) shift 1 ;; *) break ;; esac
done
cmd="$1"; shift
echo "CMD:$cmd $*" >> "$STATE/calls.log"
case "$cmd" in
  usage) echo "Current balance: 806.00 compute units"; echo "Active assignments: 0"; exit 0 ;;
  *) exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fc.chmod(0o755)
    base_env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        COLAB_ACCOUNT="ow",
        E3N_WAIT_GATE="1",
        E3N_WAIT_CHECK_SEC="0",
        E3N_WAIT_POLL_SEC="1",
        E3N_HARD_VM_OFF_EPOCH=str(int(time.time()) + 20000),
        E3N_MULTI_SESSION="1",
        E3N_MAX_SESSIONS="3",
        E3N_MAX_TOTAL_UNITS="24.6",
        E3N_STUDIES="e3_1_swap e3_4_cueswap",
        E3N_SUP_POLL_SEC="1",
        E3N_SUP_WAIT_POLL_SEC="1",
        E3N_STOP_RETRY_SEC="1",
        E3N_MIN_EFF_SEC="4",
        E3N_PAPER2_PATTERN="__never_match_test_p2__",
    )
    rp2 = subprocess.run(
        ["bash", str(ROOT / "scripts" / "stage2" / "colab_e3_nemotron_driver.sh"), str(int(time.time()) + 120), "4", "8.2", "1", "1"],
        cwd=ROOT,
        env=dict(
            base_env,
            COLAB_LOCK_DIR=str(tmp_path / "cli_p2.lock"),
            E3N_LOCAL_OUT=str(tmp_path / "out_p2"),
            E3N_DRIVER_LOG=str(tmp_path / "e3n_p2.log"),
            E3N_DRIVER_PIDFILE=str(tmp_path / "e3n_p2.pid"),
            E3N_STATEFILE=str(tmp_path / "e3n_p2.state"),
            E3N_PAPER2_FLAG_FILE=str(p2_flag),
        ),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert rp2.returncode == 0
    assert "STOPPED_PAPER2_DETECTED" in (tmp_path / "e3n_p2.log").read_text(encoding="utf-8")
    assert "CMD:new" not in (st_p2 / "calls.log").read_text(encoding="utf-8")

    # Case B: Non-zero EXIT 2 stops immediately without retrying another session.
    st_err = tmp_path / "st_err"
    st_err.mkdir()
    sup_err = tmp_path / "sup_err"
    sup_err.mkdir()
    fc.write_text(
        f"""#!/usr/bin/env bash
STATE="{st_err}"
while [ "$#" -gt 0 ]; do
  case "$1" in --auth|--config|-c) shift 2 ;; --logtostderr) shift 1 ;; *) break ;; esac
done
cmd="$1"; shift
case "$cmd" in
  usage)
    echo "Current balance: 806.00 compute units"
    [ -f "$STATE/live" ] && echo "Active assignments: 1" || echo "Active assignments: 0"
    exit 0 ;;
  new)
    n=$(cat "$STATE/new_n" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$STATE/new_n"
    echo "it-ow-l4-e3nr$n" > "$STATE/live"
    echo "[colab] Session READY."; exit 0 ;;
  sessions) [ -f "$STATE/live" ] && echo "$(cat "$STATE/live")  RUNNING" || echo "No active sessions"; exit 0 ;;
  download)
    rfile="$3"; lfile="$4"
    case "$rfile" in
      *.log) printf 'SETUP_OK\\nTraceback\\nEXIT 2\\n' > "$lfile" ;;
      *) exit 1 ;;
    esac
    exit 0 ;;
  ls) echo ""; exit 0 ;;
  upload|exec) exit 0 ;;
  stop) rm -f "$STATE/live"; exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fc.chmod(0o755)
    rerr = subprocess.run(
        ["bash", str(ROOT / "scripts" / "stage2" / "colab_e3_nemotron_driver.sh"), str(int(time.time()) + 120), "60", "8.2", "1", "1"],
        cwd=ROOT,
        env=dict(
            base_env,
            COLAB_LOCK_DIR=str(tmp_path / "cli_err.lock"),
            E3N_LOCAL_OUT=str(tmp_path / "out_err"),
            E3N_DRIVER_LOG=str(tmp_path / "e3n_err.log"),
            E3N_DRIVER_PIDFILE=str(tmp_path / "e3n_err.pid"),
            E3N_STATEFILE=str(tmp_path / "e3n_err.state"),
            SUPERVISOR_LOG_DIR=str(sup_err),
        ),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert rerr.returncode != 0
    assert (st_err / "new_n").read_text().strip() == "1"
    assert "STOPPED_ON_SESSION_ERROR" in (tmp_path / "e3n_err.log").read_text(encoding="utf-8")

    # Case C: Multi-session cap-resume uploads ONLY cache.jsonl (never .jsonl.gz!),
    # passes --gpu-mem 0.95, --cache-chunk 64, NO --effort, and completes on Session 2!
    st_ok = tmp_path / "st_ok"
    st_ok.mkdir()
    out_ok = tmp_path / "out_ok"
    out_ok.mkdir()
    (out_ok / "cache.jsonl").write_text('["k","t","stop",1]\n', encoding="utf-8")
    (out_ok / "e3_1_swap.jsonl.gz").write_bytes(b"fake_gz_should_not_be_uploaded")
    sup_ok = tmp_path / "sup_ok"
    sup_ok.mkdir()
    fc.write_text(
        f"""#!/usr/bin/env bash
STATE="{st_ok}"
while [ "$#" -gt 0 ]; do
  case "$1" in --auth|--config|-c) shift 2 ;; --logtostderr) shift 1 ;; *) break ;; esac
done
cmd="$1"; shift
case "$cmd" in
  usage)
    echo "Current balance: 806.00 compute units"
    [ -f "$STATE/live" ] && echo "Active assignments: 1" || echo "Active assignments: 0"
    exit 0 ;;
  new)
    n=$(cat "$STATE/new_n" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$STATE/new_n"
    echo "it-ow-l4-e3nr$n" > "$STATE/live"
    echo "[colab] Session READY."; exit 0 ;;
  sessions) [ -f "$STATE/live" ] && echo "$(cat "$STATE/live")  RUNNING" || echo "No active sessions"; exit 0 ;;
  upload)
    echo "UPLOAD:$3->$4" >> "$STATE/uploads.log"
    stat -f '%z' "$3" 2>/dev/null > "$STATE/up_size" || stat -c '%s' "$3" > "$STATE/up_size"
    exit 0 ;;
  exec)
    body=$(cat)
    printf '%s\\n---\\n' "$body" >> "$STATE/exec.log"
    if printf '%s' "$body" | grep -q "PUSHFILE_SIZE"; then
      echo "PUSHFILE_SIZE=$(cat "$STATE/up_size" 2>/dev/null || echo -1)"
    fi
    exit 0 ;;
  download)
    rfile="$3"; lfile="$4"
    n=$(cat "$STATE/new_n" 2>/dev/null || echo 1)
    case "$rfile" in
      *.log) [ "$n" -eq 1 ] && printf 'SETUP_OK\\n[E3] running\\n' > "$lfile" || printf 'SETUP_OK\\nDONE E3\\nEXIT 0\\n' > "$lfile" ;;
      *e3_summary.json)
        if [ "$n" -eq 1 ]; then
          printf '{{"results":{{"e3_1_swap":{{"n_rows":1}}}}}}\\n' > "$lfile"
        else
          printf '{{"results":{{"e3_1_swap":{{"n_rows":1}},"e3_4_cueswap":{{"n_rows":1}}}}}}\\n' > "$lfile"
        fi ;;
      *e3_4_cueswap.jsonl.gz)
        if [ "$n" -ge 2 ]; then
          python3 -c "import gzip, sys
with gzip.open(sys.argv[1], 'wt') as fh:
    fh.write('{{}}\\n')" "$lfile"
        else
          exit 1
        fi ;;
      *) exit 1 ;;
    esac
    exit 0 ;;
  ls)
    n=$(cat "$STATE/new_n" 2>/dev/null || echo 1)
    if [ "$n" -eq 1 ]; then printf 'e3_summary.json\\n'; else printf 'e3_summary.json\\ne3_4_cueswap.jsonl.gz\\n'; fi
    exit 0 ;;
  stop) rm -f "$STATE/live"; exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fc.chmod(0o755)
    rok = subprocess.run(
        ["bash", str(ROOT / "scripts" / "stage2" / "colab_e3_nemotron_driver.sh"), str(int(time.time()) + 120), "4", "8.2", "1", "1"],
        cwd=ROOT,
        env=dict(
            base_env,
            COLAB_LOCK_DIR=str(tmp_path / "cli_ok.lock"),
            E3N_LOCAL_OUT=str(out_ok),
            E3N_DRIVER_LOG=str(tmp_path / "e3n_ok.log"),
            E3N_DRIVER_PIDFILE=str(tmp_path / "e3n_ok.pid"),
            E3N_STATEFILE=str(tmp_path / "e3n_ok.state"),
            SUPERVISOR_LOG_DIR=str(sup_ok),
        ),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert rok.returncode == 0
    assert (st_ok / "new_n").read_text().strip() == "2"
    uploads = (st_ok / "uploads.log").read_text(encoding="utf-8")
    exec_txt = (st_ok / "exec.log").read_text(encoding="utf-8")
    log_ok = (tmp_path / "e3n_ok.log").read_text(encoding="utf-8")
    assert "_up_cache.jsonl" in uploads
    assert "e3_1_swap.jsonl.gz" not in uploads
    assert "test_nemotron-nano-9b-v2/episodes.jsonl.gz" in uploads
    assert "--gpu-mem 0.95" in exec_txt
    assert "--cache-chunk 64" in exec_txt
    assert "--effort" not in exec_txt
    assert "E3_NEMOTRON_COMPLETE" in log_ok


def test_colab_s2_pushfile_retries_size_verify_and_stops_on_exhaustion(tmp_path: Path) -> None:
    """Verify pushfile retries upload+verify up to 5x, checks remote byte size, and stops session if all tries fail."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "pmset").write_text("#!/usr/bin/env bash\necho \"Now drawing from 'AC Power'\"\n", encoding="utf-8")
    (bin_dir / "pmset").chmod(0o755)

    # Case A: Upload fails on try 1, succeeds on try 2 with truncated size (re-uploads),
    # try 3 exec drops connection (retries exec without re-uploading), try 4 matches exact byte size -> succeeds!
    st_a = tmp_path / "st_a"
    st_a.mkdir()
    (st_a / "live").write_text("1", encoding="utf-8")
    local_file = tmp_path / "cache.jsonl"
    local_file.write_text('{"k":1,"v":"abcdef"}\n' * 10, encoding="utf-8")
    expected_bytes = local_file.stat().st_size

    fc = bin_dir / "colab"
    fc.write_text(
        f"""#!/usr/bin/env bash
STATE="{st_a}"
while [ "$#" -gt 0 ]; do
  case "$1" in --auth|--config|-c) shift 2 ;; --logtostderr) shift 1 ;; *) break ;; esac
done
cmd="$1"; shift
case "$cmd" in
  upload)
    n=$(cat "$STATE/up_n" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$STATE/up_n"
    if [ "$n" -eq 1 ]; then echo "transient upload drop" >&2; exit 1; fi
    stat -f '%z' "$3" 2>/dev/null > "$STATE/up_size" || stat -c '%s' "$3" > "$STATE/up_size"
    exit 0 ;;
  exec)
    body=$(cat)
    if printf '%s' "$body" | grep -q "PUSHFILE_SIZE"; then
      en=$(cat "$STATE/ex_n" 2>/dev/null || echo 0); en=$((en+1)); echo "$en" > "$STATE/ex_n"
      if [ "$en" -eq 1 ]; then echo "PUSHFILE_SIZE=5"; exit 0; fi
      if [ "$en" -eq 2 ]; then echo "Connection was lost" >&2; exit 1; fi
      echo "PUSHFILE_SIZE=$(cat "$STATE/up_size")"
    fi
    exit 0 ;;
  sessions) [ -f "$STATE/live" ] && echo "it-fr-l4-e2r94  RUNNING" || echo "No active sessions"; exit 0 ;;
  stop) echo "STOP_CALLED" > "$STATE/stopped"; rm -f "$STATE/live"; exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fc.chmod(0o755)
    env_a = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        COLAB_ACCOUNT="fr",
        COLAB_FR_CRED="/tmp/fake_adc.json",
        COLAB_LOCK_DIR=str(tmp_path / "cli_a.lock"),
        COLAB_PUSHFILE_TRIES="5",
        COLAB_PUSHFILE_RETRY_SEC="0",
        COLAB_PUSHFILE_STOP_RETRY_SEC="0",
    )
    ra = subprocess.run(
        ["bash", str(ROOT / "scripts" / "stage2" / "colab_s2.sh"), "pushfile", "it-fr-l4-e2r94", str(local_file), "/content/out/e2/cache.jsonl"],
        cwd=ROOT,
        env=env_a,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert ra.returncode == 0, ra.stderr
    assert f"PUSHFILE_OK /content/out/e2/cache.jsonl ({expected_bytes} bytes, try 4/5)" in ra.stdout
    # Upload ran 3 times (try 1 fail, try 2 truncated, try 3 good); try 4 reused try 3's upload without re-uploading!
    assert (st_a / "up_n").read_text().strip() == "3"
    assert not (st_a / "stopped").exists()

    # Case B: All 5 pushfile tries fail inside colab_e2_driver.sh -> pushfile stops session,
    # driver's `start` fails cleanly on the stopped session, driver exits 1 with STOP_ERROR (never starts fresh turn 0)!
    st_b = tmp_path / "st_b"
    st_b.mkdir()
    out_b = tmp_path / "e2_out_b"
    out_b.mkdir()
    (out_b / "cache.jsonl").write_text('["k","t","stop",1]\n', encoding="utf-8")
    sup_b = tmp_path / "sup_b"
    sup_b.mkdir()
    fc.write_text(
        f"""#!/usr/bin/env bash
STATE="{st_b}"
while [ "$#" -gt 0 ]; do
  case "$1" in --auth|--config|-c) shift 2 ;; --logtostderr) shift 1 ;; *) break ;; esac
done
cmd="$1"; shift
case "$cmd" in
  usage)
    echo "Current balance: 356.00 compute units"
    [ -f "$STATE/live" ] && echo "Active assignments: 1" || echo "Active assignments: 0"
    exit 0 ;;
  new) touch "$STATE/live"; echo "[colab] Session READY."; exit 0 ;;
  sessions) [ -f "$STATE/live" ] && echo "it-fr-l4-e2r94  RUNNING" || echo "No active sessions"; exit 0 ;;
  upload)
    rfile="$4"
    if [[ "$rfile" == *cache.jsonl* ]]; then
      n=$(cat "$STATE/cache_up_n" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$STATE/cache_up_n"
      echo "upload broken" >&2
      exit 1
    fi
    exit 0 ;;
  exec)
    body=$(cat)
    # Fail any exec once session has been stopped by pushfile!
    if [ ! -f "$STATE/live" ]; then
      echo "session not found" >&2
      exit 1
    fi
    if printf '%s' "$body" | grep -q "run_e2_crossover_v2.py"; then
      echo "FRESH_RUN_STARTED" > "$STATE/bad_fresh_start"
    fi
    exit 0 ;;
  download|ls) exit 1 ;;
  stop) echo "STOP_CALLED" >> "$STATE/stops"; rm -f "$STATE/live"; exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fc.chmod(0o755)
    env_b = dict(
        env_a,
        COLAB_LOCK_DIR=str(tmp_path / "cli_b.lock"),
        E2_GPU_ORDER="L4",
        E2_MODEL="gpt-oss-20b",
        E2_HORIZON="extended_7turn",
        E2_LOCAL_OUT=str(out_b),
        E2_HARD_VM_OFF_EPOCH=str(int(time.time()) + 20000),
        E2_DRIVER_LOG=str(tmp_path / "e2_fail_push.log"),
        E2_DRIVER_PIDFILE=str(tmp_path / "e2_fail_push.pid"),
        E2_STATEFILE=str(tmp_path / "e2_fail_push.state"),
        E2_MULTI_SESSION="1",
        E2_MAX_SESSIONS="2",
        E2_MAX_TOTAL_UNITS="36",
        E2_WAIT_FOR_E4="0",
        E2_STOP_RETRY_SEC="1",
        SUPERVISOR_LOG_DIR=str(sup_b),
        SUPERVISOR_POLL_SEC="2",
    )
    try:
        rb = subprocess.run(
            ["bash", str(ROOT / "scripts" / "stage2" / "colab_e2_driver.sh"), str(int(time.time()) + 120), "60", "8.2", "1", "94"],
            cwd=ROOT,
            env=env_b,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        _stop_pidfile(sup_b / "supervisor_it-fr-l4-e2r94.pid")
    assert rb.returncode != 0
    assert (st_b / "cache_up_n").read_text().strip() == "5"
    assert (st_b / "stops").exists()
    assert not (st_b / "bad_fresh_start").exists()
    log_b = (tmp_path / "e2_fail_push.log").read_text(encoding="utf-8")
    assert "PUSHFILE_ABORT_STOPPED it-fr-l4-e2r94" in log_b
    assert "ERROR: failed to launch detached E2 job" in log_b
    hist_b = (out_b / "session_history.jsonl").read_text(encoding="utf-8")
    assert '"outcome": "STOP_ERROR"' in hist_b









