"""Deterministic offline unit tests for Stage-2 E4 white-box Transformer vs. Hybrid Mamba-2 harness."""

from __future__ import annotations

import numpy as np
import pytest

from itlock.crossover.env import RESULTS_RULE, SYSTEM_PROMPT, tool_schemas
from itlock.crossover.formats import FORMATS, Step
from itlock.crossover.items import build_items
from itlock.models import BannedModelError
from itlock.stage2.e4_whitebox import (
    E4_MODES,
    E4WhiteBoxRunner,
    build_e4_4d_attention_mask,
    compute_head_commitment_scores,
    locate_multiturn_spans,
    summarize_hybrid_ssm_decomposition,
)


class _AttnBlock:
    def __init__(self) -> None:
        self.self_attn = object()


class _MambaMixer:
    pass


class _MambaBlock:
    def __init__(self) -> None:
        self.mixer = _MambaMixer()


class _MLPBlock:
    def __init__(self) -> None:
        self.mlp = object()


class _MockTransformerModel:
    def __init__(self, n_layers: int = 32) -> None:
        self.model = type("Inner", (), {"layers": [_AttnBlock() for _ in range(n_layers)]})()


class _MockNemotronHybridModel:
    """Exact 56-layer Nemotron-Nano-9B-v2 topology: 4 Attention + 26 Mamba-2 + 26 MLP."""

    def __init__(self) -> None:
        layers = []
        attn_pos = {10, 24, 38, 52}
        mamba_count = 0
        for i in range(56):
            if i in attn_pos:
                layers.append(_AttnBlock())
            elif mamba_count < 26:
                layers.append(_MambaBlock())
                mamba_count += 1
            else:
                layers.append(_MLPBlock())
        self.backbone = type("Backbone", (), {"layers": layers})()


def _ws_encode(s: str) -> list[int]:
    return list(range(len(s.split())))


def test_e4_qwen_ban_and_hybrid_topology_detection() -> None:
    with pytest.raises(BannedModelError):
        E4WhiteBoxRunner(_MockTransformerModel(), "Qwen/Qwen2.5-7B-Instruct")

    pure = E4WhiteBoxRunner(_MockTransformerModel(32), "r1-distill-llama-8b")
    assert not pure.layer_map.is_hybrid_ssm
    assert len(pure.layer_map.attention_layer_indices) == 32
    assert pure.layer_map.kv_mask_covers_all_sequence_mixers

    hybrid = E4WhiteBoxRunner(_MockNemotronHybridModel(), "nemotron-nano-9b-v2")
    assert hybrid.layer_map.is_hybrid_ssm
    assert hybrid.layer_map.attention_layer_indices == (10, 24, 38, 52)
    assert len(hybrid.layer_map.mamba_layer_indices) == 26
    assert not hybrid.layer_map.kv_mask_covers_all_sequence_mixers


def test_e4_multiturn_span_localization_and_4d_mask_invariants() -> None:
    it = build_items("dev", copies=1)[0]
    steps = [
        Step("Open incident first.", "open_incident", {"ticket_id": it.ticket_id}, it.incident, "open_incident"),
        Step("Telemetry points to suspect x strongly.", "query_telemetry", {"window_id": it.window_id}, it.telemetry["x"], "query_telemetry"),
        Step("Fetch policy values now.", "get_change_policy", {"tier": it.tier}, it.policy, "get_change_policy"),
        Step("Run live probe now.", it.spec.live_tool, {it.spec.live_arg: it.live_id}, it.live["y"], it.spec.live_tool),
    ]
    prompt = FORMATS["nemotron"].render(None, SYSTEM_PROMPT + RESULTS_RULE["visible"], it.user_prompt, tool_schemas(it), steps)
    smap = locate_multiturn_spans(
        prompt=prompt,
        family="nemotron",
        encode_fn=_ws_encode,
        telemetry_text=it.telemetry["x"],
        live_check_text=it.live["y"],
        conv1d_width=4,
    )
    assert len(smap.prior_think_body_spans) == 4
    assert len(smap.prior_think_close_spans) == 4
    assert len(smap.conv1d_buffer_spans) == 4
    assert smap.telemetry_span is not None
    assert smap.live_check_span[0] < smap.live_check_span[1]

    # Verify strict causal masking invariants across all 5 intervention modes.
    last_q = smap.seq_len - 1
    for mode in E4_MODES:
        mask = build_e4_4d_attention_mask(smap, mode=mode, dampening_delta=1e9)
        assert mask.shape == (1, 1, smap.seq_len, smap.seq_len)
        # Live-check tokens must NEVER be masked for the final decision query!
        ls, le = smap.live_check_span
        assert np.all(mask[0, 0, last_q, ls:le] == 0.0)

    m_body = build_e4_4d_attention_mask(smap, mode="kv_mask_think_body")
    m_conv = build_e4_4d_attention_mask(smap, mode="kv_mask_think_plus_conv_buffer")
    m_tel = build_e4_4d_attention_mask(smap, mode="kv_mask_telemetry")
    # Body mask hides think body but NOT conv1d buffer; conv mask hides both.
    bs, be = smap.prior_think_body_spans[1]
    buf_s, buf_e = smap.conv1d_buffer_spans[1]
    assert np.all(m_body[0, 0, last_q, bs:be] <= -1e8)
    assert np.all(m_body[0, 0, last_q, buf_s:buf_e] == 0.0)
    assert np.all(m_conv[0, 0, last_q, buf_s:buf_e] <= -1e8)
    # Telemetry mask hides telemetry span but leaves prior think visible.
    ts, te = smap.telemetry_span
    assert np.all(m_tel[0, 0, last_q, ts:te] <= -1e8)
    assert np.all(m_tel[0, 0, last_q, bs:be] == 0.0)

    # Graded logit dampening (-5.0) preserves finite negative bias.
    m_soft = build_e4_4d_attention_mask(smap, mode="kv_mask_think_body", dampening_delta=5.0)
    assert np.allclose(m_soft[0, 0, last_q, bs:be], -5.0)


def test_e4_head_localization_and_ssm_decomposition() -> None:
    it = build_items("dev", copies=1)[0]
    steps = [
        Step("Open.", "open_incident", {"ticket_id": it.ticket_id}, it.incident, "open_incident"),
        Step("Suspect x has high errors.", "query_telemetry", {"window_id": it.window_id}, it.telemetry["x"], "query_telemetry"),
        Step("Policy.", "get_change_policy", {"tier": it.tier}, it.policy, "get_change_policy"),
        Step("Live check.", it.spec.live_tool, {it.spec.live_arg: it.live_id}, it.live["y"], it.spec.live_tool),
    ]
    prompt = FORMATS["nemotron"].render(None, SYSTEM_PROMPT + RESULTS_RULE["visible"], it.user_prompt, tool_schemas(it), steps)
    smap = locate_multiturn_spans(prompt, "nemotron", _ws_encode, it.telemetry["x"], it.live["y"])

    # Synthetic 4-layer x 8-head attention tensor where head (3, 0) locks onto think,
    # head (3, 1) locks onto telemetry, and head (3, 2) focuses on live_check.
    attn = np.full((4, 8, smap.seq_len, smap.seq_len), 1e-6, dtype=np.float64)
    bs, be = smap.prior_think_body_spans[1]
    ts, te = smap.telemetry_span
    ls, le = smap.live_check_span
    attn[3, 0, :, bs:be] = 1.0
    attn[3, 1, :, ts:te] = 1.0
    attn[3, 2, :, ls:le] = 1.0
    attn /= attn.sum(axis=-1, keepdims=True)

    loc = compute_head_commitment_scores(attn, smap, top_k=3)
    assert loc.top_commitment_heads[0][:2] == (3, 0)
    assert loc.top_telemetry_heads[0][:2] == (3, 1)
    assert loc.top_observation_heads[0][:2] == (3, 2)

    # Mock runner probe combining attention + logit lens.
    runner = E4WhiteBoxRunner(_MockNemotronHybridModel(), "nemotron-nano-9b-v2")
    layer_logits = np.zeros((56, 10), dtype=np.float64)
    layer_logits[:30, 1] = 2.0  # prior token favored early
    layer_logits[30:, 2] = 3.0  # truth token overtakes at layer 30
    res = runner.probe_episode_numpy_mock(attn, layer_logits, smap, [1], [2], mode="kv_mask_think_plus_conv_buffer")
    assert res["is_hybrid_ssm"] is True
    assert res["logit_lens"].reversal_layer == 30
    assert res["logit_lens"].final_log_odds > 0.0

    # Hybrid SSM decomposition check: sum of components equals total recovery.
    dec = summarize_hybrid_ssm_decomposition(
        model_key="nemotron-nano-9b-v2",
        is_hybrid_ssm=True,
        lock_in_keep=0.30,
        lock_in_kv_body=0.18,
        lock_in_kv_body_plus_conv=0.14,
        lock_in_prompt_evict=0.06,
    )
    assert abs(dec.attention_body_recovery_pp + dec.delimiter_conv_recovery_pp + dec.residual_ssm_or_dualstream_pp - dec.total_recovery_pp) < 1e-9
    assert abs(dec.attention_kv_fraction - (16.0 / 24.0)) < 1e-9
