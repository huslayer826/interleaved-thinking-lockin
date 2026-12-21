"""Tests for white-box attention allocation, KV logit dampening, logit lens, and hybrid SSM inspection."""

import numpy as np

from itlock.models import get_model_spec
from itlock.whitebox import (
    TokenSpanMap,
    apply_kv_logit_dampening,
    build_4d_dampening_mask_np,
    compute_attention_allocation,
    compute_logit_lens_belief_update,
    inspect_model_layers,
)
from itlock.whitebox.metrics import softmax_last_axis


def test_attention_allocation_and_kv_dampening_shifts_mass_to_tool_response() -> None:
    # Sequence length 20: prompt [0,4), think [4,12), tool_call [12,15), tool_obs [15,20)
    spans = TokenSpanMap(
        prompt_span=(0, 4),
        prior_think_span=(4, 12),
        tool_call_span=(12, 15),
        tool_response_span=(15, 20),
    )
    # Build raw pre-softmax logits (L=6, H=4, Q=2, K=20) where late layers attend heavily to <think>.
    logits = np.zeros((6, 4, 2, 20), dtype=np.float64)
    logits[4:, :, :, 4:12] = 3.5  # strong commitment anchor in late layers
    logits[4:, :, :, 15:20] = 1.0

    base_attn = softmax_last_axis(logits)
    base_summary = compute_attention_allocation(base_attn, spans)
    assert base_summary.late_layer_prior_think_mass > base_summary.late_layer_tool_response_mass
    assert base_summary.late_layer_commitment_ratio > 0.85

    # Dampen prior <think> KV logits by delta = 4.0 -> mass shifts causally to <tool_response>!
    damp_logits = apply_kv_logit_dampening(logits, spans.prior_think_span, dampening_delta=4.0)
    damp_attn = softmax_last_axis(damp_logits)
    damp_summary = compute_attention_allocation(damp_attn, spans)
    assert damp_summary.late_layer_tool_response_mass > base_summary.late_layer_tool_response_mass
    assert damp_summary.late_layer_commitment_ratio < 0.30
    assert base_summary.late_layer_commitment_ratio - damp_summary.late_layer_commitment_ratio > 0.60


def test_logit_lens_tracks_belief_reversal_layer() -> None:
    # 8 layers, vocab 10. H_init = [2], H_alt = [7].
    # Layers 0..4 favor H_init; layers 5..7 flip to H_alt.
    layer_logits = np.zeros((8, 10), dtype=np.float64)
    layer_logits[:5, 2] = 3.0
    layer_logits[:5, 7] = 0.5
    layer_logits[5:, 2] = 0.5
    layer_logits[5:, 7] = 3.5

    traj = compute_logit_lens_belief_update(layer_logits, h_init_token_ids=[2], h_alt_token_ids=[7])
    assert traj.reversal_layer == 5
    assert traj.final_log_odds > 2.5
    assert traj.layer_log_odds_alt_minus_init[0] < 0.0


def test_inspect_model_layers_distinguishes_pure_transformer_vs_hybrid_ssm() -> None:
    class FakeAttnBlock:
        self_attn = object()

    class FakeMambaMixer:
        pass

    class FakeMamba2Layer:
        mixer = FakeMambaMixer()

    class FakeModel:
        def __init__(self, layers):
            self.model = type("Inner", (), {"layers": layers})()

    pure_model = FakeModel([FakeAttnBlock() for _ in range(4)])
    pure_map = inspect_model_layers(pure_model, get_model_spec("olmo-3-7b-think"))
    assert not pure_map.is_hybrid_ssm
    assert pure_map.kv_mask_covers_all_sequence_mixers
    assert pure_map.attention_layer_indices == (0, 1, 2, 3)

    hybrid_model = FakeModel([FakeMamba2Layer(), FakeMamba2Layer(), FakeAttnBlock(), FakeMamba2Layer()])
    hybrid_map = inspect_model_layers(hybrid_model, get_model_spec("nemotron-nano-9b-v2"))
    assert hybrid_map.is_hybrid_ssm
    assert not hybrid_map.kv_mask_covers_all_sequence_mixers
    assert hybrid_map.attention_layer_indices == (2,)
    assert hybrid_map.mamba_layer_indices == (0, 1, 3)


def test_4d_dampening_mask_shape_and_semantics() -> None:
    mask4d = build_4d_dampening_mask_np(
        total_seq_len=16,
        prior_think_span=(4, 9),
        dampening_delta=2.5,
        query_start=0,
    )
    assert mask4d.shape == (1, 1, 16, 16)
    # Queries inside or before think [0..8] are not dampened; queries after think [9..15] dampen [4..9).
    assert np.all(mask4d[0, 0, 8, 4:9] == 0.0)
    assert np.allclose(mask4d[0, 0, 12, 4:9], -2.5)
    assert np.all(mask4d[0, 0, 12, 9:13] == 0.0)
