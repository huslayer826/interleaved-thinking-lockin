"""Deterministic offline unit tests for Stage-2 E6/E7 multi-turn radix prefix-cache Pareto simulator."""

from __future__ import annotations

from pathlib import Path
import gzip
import json
import pytest

from itlock.models import BannedModelError
from itlock.stage2.e7_systems_sim import (
    ARCH_MEMORY_PROFILES,
    TurnTokenBlock,
    replay_stage1_episodes_for_pareto,
    simulate_multiturn_trajectory,
)


def test_e7_qwen_ban_and_arch_profiles() -> None:
    with pytest.raises(BannedModelError):
        simulate_multiturn_trajectory("Qwen/Qwen3-32B", 512, [], "keep_all")

    assert ARCH_MEMORY_PROFILES["nemotron-nano-9b-v2"].ssm_state_bytes_per_seq > 0
    assert ARCH_MEMORY_PROFILES["gpt-oss-20b"].ssm_state_bytes_per_seq == 0
    assert ARCH_MEMORY_PROFILES["nemotron-nano-9b-v2"].kv_bytes_per_token < ARCH_MEMORY_PROFILES["olmo-3-32b-think"].kv_bytes_per_token


def test_e7_radix_mask_dominates_text_stripping_on_prefix_hits_and_keep_all_on_kv_hbm() -> None:
    turns = [
        TurnTokenBlock(think_tokens=200, call_tokens=30, obs_tokens=120, is_refuting=False, note_tokens_generated=400, note_tokens_inserted=24),
        TurnTokenBlock(think_tokens=240, call_tokens=30, obs_tokens=160, is_refuting=False, note_tokens_generated=420, note_tokens_inserted=28),
        TurnTokenBlock(think_tokens=180, call_tokens=30, obs_tokens=140, is_refuting=False, note_tokens_generated=380, note_tokens_inserted=20),
        TurnTokenBlock(think_tokens=220, call_tokens=30, obs_tokens=150, is_refuting=True, note_tokens_generated=0, note_tokens_inserted=0),
        TurnTokenBlock(think_tokens=200, call_tokens=35, obs_tokens=10, is_refuting=False),
    ]

    keep = simulate_multiturn_trajectory("gpt-oss-20b", 600, turns, "keep_all", block_size=16)
    strip = simulate_multiturn_trajectory("gpt-oss-20b", 600, turns, "strip_all_text", block_size=16)
    last1 = simulate_multiturn_trajectory("gpt-oss-20b", 600, turns, "keep_last_text", block_size=16)
    notes = simulate_multiturn_trajectory("gpt-oss-20b", 600, turns, "isolated_notes_strip", block_size=16)
    portal = simulate_multiturn_trajectory("gpt-oss-20b", 600, turns, "radix_visibility_mask_on_refute", block_size=16)

    # Text stripping reduces prefix-cache hits vs. keep_all, and sliding-window (`keep_last_text`)
    # causes severe prefix-cache thrashing (matching Think or Remember 2611.10982) by mutating turn t-2!
    assert keep.prefix_cache_hit_rate > strip.prefix_cache_hit_rate + 0.08
    assert strip.recomputed_prefill_tokens > keep.recomputed_prefill_tokens
    assert keep.prefix_cache_hit_rate > last1.prefix_cache_hit_rate + 0.25
    assert last1.recomputed_prefill_tokens > keep.recomputed_prefill_tokens * 2.0

    # Isolated notes incurs 4 extra note-taker calls and higher total decode tokens.
    assert notes.extra_llm_calls == 4
    assert notes.total_decode_tokens > keep.total_decode_tokens

    # PORTAL-compatible radix visibility mask preserves keep_all's exact prefix-cache hit rate
    # with ZERO extra forward passes while lowering peak active KV HBM on the refuting turn!
    assert portal.prefix_cache_hit_rate == pytest.approx(keep.prefix_cache_hit_rate)
    assert portal.recomputed_prefill_tokens == keep.recomputed_prefill_tokens
    assert portal.extra_llm_calls == 0
    assert portal.peak_active_kv_tokens < keep.peak_active_kv_tokens
    assert portal.peak_hbm_mb < keep.peak_hbm_mb


def test_e7_hybrid_ssm_fixed_state_overhead_accounted() -> None:
    turns = [
        TurnTokenBlock(think_tokens=300, call_tokens=30, obs_tokens=150, is_refuting=True),
        TurnTokenBlock(think_tokens=300, call_tokens=30, obs_tokens=150, is_refuting=False),
    ]
    nemo = simulate_multiturn_trajectory("nemotron-nano-9b-v2", 512, turns, "keep_all")
    # Nemotron disables prefix caching in vLLM (`supports_prefix_cache=False`) and carries ~130 MB fixed Mamba-2 state.
    assert nemo.prefix_cache_hit_rate == 0.0
    assert nemo.peak_hbm_mb > 125.0


def test_e7_replay_respects_turn0_prompt_chars_and_arch_prefix_cache(tmp_path: Path) -> None:
    ep = {
        "policy": "keep",
        "results": "visible",
        "evidence": "conflict",
        "success": True,
        "prompt_chars": 15000,
        "note_tokens": 0,
        "log": [
            {"turn": 0, "tokens": 120, "prompt_chars": 2400, "raw": "a" * 360 + "b" * 120, "think": "a" * 360, "kind": "open_incident"},
            {"turn": 1, "tokens": 140, "prompt_chars": 3000, "raw": "a" * 420 + "b" * 140, "think": "a" * 420, "kind": "query_telemetry"},
            {"turn": 2, "tokens": 100, "prompt_chars": 3600, "raw": "a" * 300 + "b" * 100, "think": "a" * 300, "kind": "get_change_policy"},
            {"turn": 3, "tokens": 110, "prompt_chars": 4200, "raw": "a" * 330 + "b" * 110, "think": "a" * 330, "kind": "probe_schema"},
            {"turn": 4, "tokens": 130, "prompt_chars": 4800, "raw": "a" * 390 + "b" * 130, "think": "a" * 390, "kind": "submit"},
        ],
        "steps": [
            {"result": "x" * 400, "kind": "open_incident", "note": ""},
            {"result": "x" * 500, "kind": "query_telemetry", "note": ""},
            {"result": "x" * 400, "kind": "get_change_policy", "note": ""},
            {"result": "x" * 450, "kind": "probe_schema", "note": ""},
        ],
    }
    p = tmp_path / "eps.jsonl.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(ep) + "\n")

    gpt_out = replay_stage1_episodes_for_pareto(p, "gpt-oss-20b")
    gpt_rows = {r["policy_label"]: r for r in gpt_out["rows"]}
    # Turn-0 base_toks is ~600 (2400/4), NOT clamped to 256, so peak KV > 1400 tokens.
    assert gpt_rows["keep|visible"]["mean_peak_kv_tokens"] > 1400
    assert gpt_rows["projected_radix_mask|visible"]["prefix_cache_hit_rate"] == pytest.approx(
        gpt_rows["keep|visible"]["prefix_cache_hit_rate"]
    )
    assert gpt_rows["projected_radix_mask|visible"]["mean_peak_kv_tokens"] < gpt_rows["keep|visible"]["mean_peak_kv_tokens"]

    # Hybrid SSM (`nemotron-nano-9b-v2`) does not support standard radix prefix caching (`hit_rate == 0.0`).
    nemo_out = replay_stage1_episodes_for_pareto(p, "nemotron-nano-9b-v2")
    nemo_rows = {r["policy_label"]: r for r in nemo_out["rows"]}
    assert nemo_rows["keep|visible"]["prefix_cache_hit_rate"] == 0.0
    assert nemo_rows["projected_radix_mask|visible"]["prefix_cache_hit_rate"] == 0.0
    assert nemo_rows["projected_radix_mask|visible"]["mean_peak_kv_tokens"] < nemo_rows["keep|visible"]["mean_peak_kv_tokens"]
