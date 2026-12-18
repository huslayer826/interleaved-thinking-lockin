"""End-to-end offline tests for paired statistics, Stage-1 runner, and Go/No-Go gate."""

from pathlib import Path

from itlock.benchmark import build_stage1_benchmark
from itlock.eval import (
    DeterministicMockBackend,
    evaluate_stage1_gate,
    paired_bootstrap_ci,
    run_stage1_for_model,
)
from scripts.run_stage1 import main as cli_main


def test_paired_bootstrap_ci_detects_signal_and_null() -> None:
    ci_pos = paired_bootstrap_ci([0.3, 0.25, 0.35, 0.2, 0.4] * 20)
    assert ci_pos.excludes_zero_positive
    assert ci_pos.mean > 0.25

    ci_null = paired_bootstrap_ci([0.1, -0.1] * 50)
    assert not ci_null.excludes_zero_positive
    assert not ci_null.excludes_zero_negative


def test_end_to_end_stage1_go_and_nogo_gates() -> None:
    eps = build_stage1_benchmark(per_domain=64)  # Full 256-pair Stage-1 benchmark
    assert len(eps) == 256

    # Case 1: Strong double dissociation + self-authorship + SGTE Pareto win across 3 families -> GO.
    go_backend = DeterministicMockBackend(
        seed=202701,
        p_confirm_keep=0.94,
        p_confirm_strip=0.70,
        p_refute_keep=0.45,
        p_refute_strip=0.88,
        p_refute_third_party=0.80,
        natural_ending_prob=1.0,
    )
    summaries = []
    for mkey in ["olmo-3-7b-think", "r1-distill-llama-8b", "nemotron-nano-9b-v2"]:
        _, s = run_stage1_for_model(eps, mkey, go_backend)
        assert all(rate == 1.0 for rate in s.natural_ending_rates.values())
        assert s.passes_double_dissociation
        assert s.passes_self_authorship_or_causal
        assert s.passes_sgte_pareto
        summaries.append(s)

    verdict_go = evaluate_stage1_gate(summaries)
    assert verdict_go.decision == "GO"
    assert len(verdict_go.families_passing_dd) == 3

    # Case 2: Null phenomenon (keep_think always wins) -> NO-GO.
    nogo_backend = DeterministicMockBackend(
        seed=202701,
        p_confirm_keep=0.90,
        p_confirm_strip=0.75,
        p_refute_keep=0.85,
        p_refute_strip=0.80,
        p_refute_third_party=0.84,
        natural_ending_prob=0.80,  # also triggers natural-ending warning
    )
    nogo_summaries = []
    for mkey in ["olmo-3-7b-think", "r1-distill-llama-8b", "nemotron-nano-9b-v2"]:
        _, s = run_stage1_for_model(eps, mkey, nogo_backend)
        nogo_summaries.append(s)

    verdict_nogo = evaluate_stage1_gate(nogo_summaries)
    assert verdict_nogo.decision == "NO-GO"
    assert len(verdict_nogo.warnings) == 1


def test_cli_dry_run_writes_summary_and_jsonl(tmp_path: Path) -> None:
    rc = cli_main(
        [
            "--models",
            "olmo-3-7b-think",
            "r1-distill-llama-8b",
            "nemotron-nano-9b-v2",
            "--backend",
            "mock",
            "--per-domain",
            "8",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert (tmp_path / "stage1_summary.json").exists()
    assert (tmp_path / "olmo-3-7b-think_medium.jsonl").exists()
