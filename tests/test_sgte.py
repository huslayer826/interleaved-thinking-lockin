"""Tests for zero-extra-pass SGTE surprise, selective span eviction, and radix visibility masks."""

import numpy as np

from itlock.sgte import (
    SGTEConfig,
    build_causal_visibility_mask,
    calibrate_threshold_tau,
    compute_prefill_surprise_from_logits,
    decide_sgte,
    estimate_kv_accounting,
)


def test_prefill_surprise_separates_confirming_vs_refuting_logits() -> None:
    vocab = 32
    t_len = 16
    targets = np.arange(t_len) % vocab

    # Confirming: high logit on ground-truth token -> low NLL, low entropy.
    confirm_logits = np.full((t_len, vocab), -2.0, dtype=np.float64)
    confirm_logits[np.arange(t_len), targets] = 6.0

    # Refuting: uniform/wrong logits -> high NLL and high entropy jump.
    refute_logits = np.zeros((t_len, vocab), dtype=np.float64)
    refute_logits[np.arange(t_len), (targets + 1) % vocab] = 3.0

    m_conf = compute_prefill_surprise_from_logits(confirm_logits, targets, baseline_entropy=0.2)
    m_ref = compute_prefill_surprise_from_logits(refute_logits, targets, baseline_entropy=0.2)

    assert m_conf.mean_nll < 0.2
    assert m_ref.mean_nll > 3.0
    assert m_ref.composite_surprise > m_conf.composite_surprise + 2.5

    tau, bacc = calibrate_threshold_tau([m_conf.composite_surprise], [m_ref.composite_surprise])
    assert bacc == 1.0
    cfg = SGTEConfig(threshold_tau=tau)

    d_conf = decide_sgte(m_conf, prior_think_span=(20, 80), config=cfg, tool_call_span=(80, 95), tool_obs_span=(95, 111))
    d_ref = decide_sgte(m_ref, prior_think_span=(20, 80), config=cfg, tool_call_span=(80, 95), tool_obs_span=(95, 111))

    assert d_conf.evict_prior_think is False
    assert d_conf.evicted_span is None
    assert d_ref.evict_prior_think is True
    assert d_ref.evicted_span == (20, 80)
    # Tool call and tool obs spans are ALWAYS preserved.
    assert d_ref.preserved_tool_call_span == (80, 95)
    assert d_ref.preserved_tool_obs_span == (95, 111)


def test_causal_visibility_mask_blocks_only_evicted_think_for_turn2() -> None:
    # Sequence: prompt [0,10), think [10,25), tool_call [25,30), tool_obs [30,40), turn2 [40,45)
    mask = build_causal_visibility_mask(
        total_seq_len=45,
        evicted_spans=[(10, 25)],
        query_start=40,
        mask_value=-1e9,
    )
    assert mask.shape == (5, 45)
    # Query at pos 40 (row 0) sees prompt [0,10), tool_call [25,30), tool_obs [30,40), self 40.
    assert np.all(mask[0, 0:10] == 0.0)
    assert np.all(mask[0, 10:25] == -1e9)
    assert np.all(mask[0, 25:41] == 0.0)
    # Future keys [41,45) masked causally.
    assert np.all(mask[0, 41:45] == -1e9)


def test_kv_accounting_shows_zero_extra_pass_and_radix_reuse() -> None:
    keep = estimate_kv_accounting(100, 300, 30, 80, "keep_think")
    strip = estimate_kv_accounting(100, 300, 30, 80, "strip_think")
    sgte_evict = estimate_kv_accounting(100, 300, 30, 80, "sgte_kv_mask", sgte_evict=True)
    sgte_keep = estimate_kv_accounting(100, 300, 30, 80, "sgte_kv_mask", sgte_evict=False)

    assert sgte_evict.extra_forward_passes == 0
    assert sgte_evict.active_kv_tokens == strip.active_kv_tokens < keep.active_kv_tokens
    # Unlike strip_think, sgte_kv_mask preserves full pre-tool prefix reuse!
    assert sgte_evict.prefix_reused_tokens == keep.prefix_reused_tokens > strip.prefix_reused_tokens
    assert sgte_keep.active_kv_tokens == keep.active_kv_tokens
