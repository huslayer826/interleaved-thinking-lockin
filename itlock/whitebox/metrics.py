"""Pure-NumPy mechanistic metrics: attention allocation, KV logit dampening, and logit-lens updates."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TokenSpanMap:
    """Half-open token index spans `[start, end)` inside a Turn-2 sequence."""

    prompt_span: tuple[int, int]
    prior_think_span: tuple[int, int] | None
    tool_call_span: tuple[int, int]
    tool_response_span: tuple[int, int]
    external_note_span: tuple[int, int] | None = None

    def validate(self, seq_len: int) -> None:
        for name, sp in [
            ("prompt_span", self.prompt_span),
            ("prior_think_span", self.prior_think_span),
            ("tool_call_span", self.tool_call_span),
            ("tool_response_span", self.tool_response_span),
            ("external_note_span", self.external_note_span),
        ]:
            if sp is None:
                continue
            s, e = sp
            if not (0 <= s <= e <= seq_len):
                raise ValueError(f"{name}={sp} invalid for seq_len={seq_len}")


@dataclass(frozen=True)
class AttentionAllocationSummary:
    """Layer-wise and late-layer attention mass allocated to each semantic span."""

    layer_mass_prompt: tuple[float, ...]
    layer_mass_prior_think: tuple[float, ...]
    layer_mass_tool_call: tuple[float, ...]
    layer_mass_tool_response: tuple[float, ...]
    layer_commitment_ratio: tuple[float, ...]
    late_layer_prior_think_mass: float
    late_layer_tool_response_mass: float
    late_layer_commitment_ratio: float


def compute_attention_allocation(
    attention_weights: np.ndarray,
    spans: TokenSpanMap,
    late_layer_fraction: float = 1.0 / 3.0,
) -> AttentionAllocationSummary:
    """Compute attention mass from Turn-2 queries to semantic spans across layers.

    Parameters
    ----------
    attention_weights:
        Float array of shape `(num_layers, num_heads, num_queries, seq_len)` whose last axis
        sums to ~1.0 (post-softmax attention probabilities).
    spans:
        Token spans identifying prompt, prior `<think>`, `<tool_call>`, and `<tool_response>`.
    """
    attn = np.asarray(attention_weights, dtype=np.float64)
    if attn.ndim != 4:
        raise ValueError(f"Expected 4D attention array (L, H, Q, K), got shape {attn.shape}")
    num_layers, _, _, seq_len = attn.shape
    spans.validate(seq_len)

    def _span_mass(sp: tuple[int, int] | None) -> np.ndarray:
        if sp is None or sp[0] >= sp[1]:
            return np.zeros((num_layers,), dtype=np.float64)
        # Sum over keys in span, average over heads and query positions.
        return np.mean(np.sum(attn[:, :, :, sp[0] : sp[1]], axis=-1), axis=(1, 2))

    m_prompt = _span_mass(spans.prompt_span)
    m_think = _span_mass(spans.prior_think_span)
    m_call = _span_mass(spans.tool_call_span)
    m_resp = _span_mass(spans.tool_response_span)

    eps = 1e-12
    car = m_think / (m_think + m_resp + eps)

    late_start = max(0, int(np.floor(num_layers * (1.0 - late_layer_fraction))))
    return AttentionAllocationSummary(
        layer_mass_prompt=tuple(float(x) for x in m_prompt),
        layer_mass_prior_think=tuple(float(x) for x in m_think),
        layer_mass_tool_call=tuple(float(x) for x in m_call),
        layer_mass_tool_response=tuple(float(x) for x in m_resp),
        layer_commitment_ratio=tuple(float(x) for x in car),
        late_layer_prior_think_mass=float(np.mean(m_think[late_start:])),
        late_layer_tool_response_mass=float(np.mean(m_resp[late_start:])),
        late_layer_commitment_ratio=float(np.mean(car[late_start:])),
    )


def apply_kv_logit_dampening(
    attn_logits: np.ndarray,
    prior_think_span: tuple[int, int] | None,
    dampening_delta: float,
) -> np.ndarray:
    """Apply causal additive attention-logit dampening `-dampening_delta` to prior `<think>` keys.

    `dampening_delta = 0.0` leaves attention unchanged; `dampening_delta > 0.0` suppresses
    commitment anchors in `<think>` and shifts post-softmax mass onto fresh `<tool_response>`;
    `dampening_delta -> +inf` reproduces full KV visibility-mask eviction.
    """
    if dampening_delta < 0.0:
        raise ValueError("dampening_delta must be non-negative.")
    out = np.array(attn_logits, dtype=np.float64, copy=True)
    if prior_think_span is None or dampening_delta == 0.0:
        return out
    s, e = prior_think_span
    if s < e:
        out[..., s:e] -= float(dampening_delta)
    return out


def softmax_last_axis(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


@dataclass(frozen=True)
class LogitLensTrajectory:
    """Layer-wise belief-update trajectory measured via logit lens."""

    layer_log_odds_alt_minus_init: tuple[float, ...]
    layer_prob_alt: tuple[float, ...]
    layer_prob_init: tuple[float, ...]
    reversal_layer: int | None
    final_log_odds: float


def compute_logit_lens_belief_update(
    layer_logits: np.ndarray,
    h_init_token_ids: list[int],
    h_alt_token_ids: list[int],
) -> LogitLensTrajectory:
    """Track layer-by-layer belief revision `log P_l(H_alt) - log P_l(H_init)` via logit lens.

    Parameters
    ----------
    layer_logits:
        Float array of shape `(num_layers, vocab_size)` obtained by projecting each layer's
        residual stream at the Turn-2 decision token through the model's final norm + `lm_head`.
    h_init_token_ids:
        Token IDs identifying the refuted initial hypothesis `H_init`.
    h_alt_token_ids:
        Token IDs identifying the tool-supported alternative hypothesis `H_alt`.
    """
    logits = np.asarray(layer_logits, dtype=np.float64)
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D layer_logits (L, V), got shape {logits.shape}")
    if not h_init_token_ids or not h_alt_token_ids:
        raise ValueError("h_init_token_ids and h_alt_token_ids must be non-empty.")

    probs = softmax_last_axis(logits)
    eps = 1e-12
    p_init = np.sum(probs[:, h_init_token_ids], axis=-1)
    p_alt = np.sum(probs[:, h_alt_token_ids], axis=-1)
    log_odds = np.log(p_alt + eps) - np.log(p_init + eps)

    # First layer where H_alt overtakes H_init and remains > 0 at final layer.
    reversal: int | None = None
    for layer_idx, margin in enumerate(log_odds):
        if margin > 0.0:
            reversal = int(layer_idx)
            break

    return LogitLensTrajectory(
        layer_log_odds_alt_minus_init=tuple(float(x) for x in log_odds),
        layer_prob_alt=tuple(float(x) for x in p_alt),
        layer_prob_init=tuple(float(x) for x in p_init),
        reversal_layer=reversal,
        final_log_odds=float(log_odds[-1]),
    )
