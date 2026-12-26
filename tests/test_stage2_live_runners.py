"""Deterministic offline unit tests for Stage-2 live runners (E2, E3, E4, Magistral, Cache)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from itlock.crossover.formats import Step
from itlock.stage2.formats_s2 import STAGE2_FORMATS, get_stage2_format
from itlock.stage2.vllm_runner import Stage2Cache

ROOT = Path(__file__).resolve().parents[1]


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
