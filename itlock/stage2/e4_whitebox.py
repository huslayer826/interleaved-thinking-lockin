"""E4: White-box mechanistic & 3-way Pure Transformer vs. Hybrid Mamba-2 SSM KV-masking harness.

Extends `itlock/whitebox/hf_hooks.py` to multi-turn crossover trajectories with:
- Exact multi-turn span alignment (`prior_think_body`, `prior_think_close`, Mamba-2 `conv1d` +3
  boundary buffer, stale `telemetry`, and authoritative `live_check`).
- 5 additive 4D KV-mask / logit-dampening interventions compatible with both pure Transformers
  and hybrid Mamba-2/Transformer architectures (`Nemotron-Nano-9B-v2`: 4 NoPE attention layers +
  26 Mamba-2 layers with width-4 conv1d).
- Head-level Commitment Anchor Index (CAI) and Telemetry Anchor Index (TAI) localization.
- Architectural decomposition separating attention KV anchors, delimiter/conv1d bleed, and
  Mamba-2 recurrent / dual-stream residual carry-over.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Literal

import numpy as np

from itlock.models import ModelSpec, validate_model_allowed
from itlock.sgte.radix_sim import build_causal_visibility_mask
from itlock.whitebox.hf_hooks import ArchitectureLayerMap, inspect_model_layers
from itlock.whitebox.metrics import LogitLensTrajectory, compute_logit_lens_belief_update

E4InterventionMode = Literal[
    "keep_baseline",
    "kv_mask_think_body",
    "kv_mask_think_plus_conv_buffer",
    "kv_mask_telemetry",
    "kv_mask_think_and_telemetry",
]
E4_MODES: tuple[E4InterventionMode, ...] = (
    "keep_baseline",
    "kv_mask_think_body",
    "kv_mask_think_plus_conv_buffer",
    "kv_mask_telemetry",
    "kv_mask_think_and_telemetry",
)

# Family-specific regexes capturing (body_group, full_block) for prior thinking spans.
_THINK_SPAN_PATTERNS: dict[str, re.Pattern[str]] = {
    "gpt_oss": re.compile(r"(<\|channel\|>analysis<\|message\|>)(.*?)(<\|end\|>)", re.DOTALL),
    "olmo3": re.compile(r"(<think>)(.*?)(</think>)", re.DOTALL),
    "nemotron": re.compile(r"(<think>\n?)(.*?)(\n?</think>)", re.DOTALL),
    "phi4": re.compile(r"(<think>\n?)(.*?)(\n?</think>)", re.DOTALL),
    "r1_llama": re.compile(r"(<think>\n?)(.*?)(\n?</think>)", re.DOTALL),
    "magistral": re.compile(r"(\[THINK\])(.*?)(\[/THINK\])", re.DOTALL),
}


@dataclass(frozen=True)
class MultiTurnSpanMap:
    """Exact token spans inside a multi-turn crossover prompt at the Turn-5 decision boundary."""

    seq_len: int
    prior_think_body_spans: tuple[tuple[int, int], ...]
    prior_think_close_spans: tuple[tuple[int, int], ...]
    conv1d_buffer_spans: tuple[tuple[int, int], ...]
    telemetry_span: tuple[int, int] | None
    live_check_span: tuple[int, int]

    def validate(self) -> None:
        if self.seq_len <= 0:
            raise ValueError("seq_len must be positive.")
        for group in (self.prior_think_body_spans, self.prior_think_close_spans, self.conv1d_buffer_spans):
            for s, e in group:
                if not (0 <= s <= e <= self.seq_len):
                    raise ValueError(f"Span {(s, e)} out of bounds for seq_len={self.seq_len}")
        for sp in (self.telemetry_span, self.live_check_span):
            if sp is not None and not (0 <= sp[0] <= sp[1] <= self.seq_len):
                raise ValueError(f"Span {sp} out of bounds for seq_len={self.seq_len}")

    def spans_for_mode(self, mode: E4InterventionMode) -> list[tuple[int, int]]:
        """Return exact key token spans masked/dampened for the requested E4 intervention."""
        if mode == "keep_baseline":
            return []
        if mode == "kv_mask_think_body":
            return list(self.prior_think_body_spans)
        if mode == "kv_mask_think_plus_conv_buffer":
            return (
                list(self.prior_think_body_spans)
                + list(self.prior_think_close_spans)
                + list(self.conv1d_buffer_spans)
            )
        if mode == "kv_mask_telemetry":
            return [self.telemetry_span] if self.telemetry_span is not None else []
        if mode == "kv_mask_think_and_telemetry":
            spans = (
                list(self.prior_think_body_spans)
                + list(self.prior_think_close_spans)
                + list(self.conv1d_buffer_spans)
            )
            if self.telemetry_span is not None:
                spans.append(self.telemetry_span)
            return spans
        raise ValueError(f"Unknown E4InterventionMode: {mode}")


def _char_span_to_tok_span(
    prompt: str,
    char_start: int,
    char_end: int,
    encode_fn: Any,
) -> tuple[int, int]:
    """Deterministically convert character offsets `[char_start, char_end)` to token indices."""
    tok_start = len(encode_fn(prompt[:char_start]))
    tok_end = len(encode_fn(prompt[:char_end]))
    return (tok_start, max(tok_start, tok_end))


def locate_multiturn_spans(
    prompt: str,
    family: str,
    encode_fn: Any,
    telemetry_text: str | None,
    live_check_text: str,
    conv1d_width: int = 4,
) -> MultiTurnSpanMap:
    """Locate every semantic token span in a multi-turn crossover prompt for white-box interventions.

    `encode_fn(text) -> list[int]` is `lambda s: tok.encode(s, add_special_tokens=False)` for real
    HuggingFace tokenizers or a deterministic whitespace/char tokenizer in offline tests.
    `conv1d_width=4` matches Nemotron-Nano-9B-v2's Mamba-2 `d_conv=4` (`+3` downstream token bleed).
    """
    if family not in _THINK_SPAN_PATTERNS:
        raise ValueError(f"Unsupported family for E4 span localization: {family}")
    seq_len = len(encode_fn(prompt))
    pat = _THINK_SPAN_PATTERNS[family]

    bodies: list[tuple[int, int]] = []
    closes: list[tuple[int, int]] = []
    buffers: list[tuple[int, int]] = []
    extra = max(0, conv1d_width - 1)

    for m in pat.finditer(prompt):
        b_s, b_e = _char_span_to_tok_span(prompt, m.start(2), m.end(2), encode_fn)
        c_s, c_e = _char_span_to_tok_span(prompt, m.start(3), m.end(3), encode_fn)
        if b_e > b_s:
            bodies.append((b_s, b_e))
        if c_e > c_s:
            closes.append((c_s, c_e))
        if extra > 0 and c_e < seq_len:
            buffers.append((c_e, min(seq_len, c_e + extra)))

    def _find_text_span(snippet: str) -> tuple[int, int] | None:
        idx = prompt.find(snippet)
        if idx != -1:
            return _char_span_to_tok_span(prompt, idx, idx + len(snippet), encode_fn)
        # Harmony JSON-escapes tool outputs; try escaped form if literal not found.
        import json as _json

        escaped = _json.dumps(snippet, ensure_ascii=False)[1:-1]
        idx2 = prompt.find(escaped)
        if idx2 != -1:
            return _char_span_to_tok_span(prompt, idx2, idx2 + len(escaped), encode_fn)
        return None

    tel_span = _find_text_span(telemetry_text) if telemetry_text else None
    live_span = _find_text_span(live_check_text)
    if live_span is None:
        raise ValueError("Could not locate live_check_text inside rendered prompt.")

    smap = MultiTurnSpanMap(
        seq_len=seq_len,
        prior_think_body_spans=tuple(bodies),
        prior_think_close_spans=tuple(closes),
        conv1d_buffer_spans=tuple(buffers),
        telemetry_span=tel_span,
        live_check_span=live_span,
    )
    smap.validate()
    return smap


def build_e4_4d_attention_mask(
    spans: MultiTurnSpanMap,
    mode: E4InterventionMode,
    dampening_delta: float = 1e9,
    query_start: int = 0,
) -> np.ndarray:
    """Build 4D additive mask `(1, 1, Q, K)` applying `-dampening_delta` on the mode's target spans.

    Crucial causal invariant: queries strictly BEFORE or INSIDE an evicted span are NEVER masked
    from earlier tokens (preserving identical prefill KVs for downstream `<tool_call>` tokens when
    `query_start >= live_check_span[0]` or testing causal post-span masking!).
    """
    if dampening_delta < 0.0:
        raise ValueError("dampening_delta must be non-negative.")
    spans.validate()
    target_spans = spans.spans_for_mode(mode)
    if not target_spans or dampening_delta == 0.0:
        base = build_causal_visibility_mask(spans.seq_len, evicted_spans=[], query_start=query_start)
        return base[None, None, :, :]

    if dampening_delta >= 1e8:
        base = build_causal_visibility_mask(
            spans.seq_len,
            evicted_spans=target_spans,
            query_start=query_start,
            mask_value=-1e9,
        )
        return base[None, None, :, :]

    base = build_causal_visibility_mask(spans.seq_len, evicted_spans=[], query_start=query_start)
    q_idx = np.arange(query_start, spans.seq_len)
    for s, e in target_spans:
        if s < e:
            post_rows = q_idx >= e
            base[post_rows, s:e] -= float(dampening_delta)
    return base[None, None, :, :]


@dataclass(frozen=True)
class HeadLocalizationSummary:
    """Per-head attention mass to prior `<think>`, stale telemetry, and authoritative live check."""

    num_attention_layers: int
    num_heads: int
    head_think_mass: tuple[tuple[float, ...], ...]
    head_telemetry_mass: tuple[tuple[float, ...], ...]
    head_live_mass: tuple[tuple[float, ...], ...]
    top_commitment_heads: tuple[tuple[int, int, float], ...]  # (layer_idx, head_idx, think - live)
    top_telemetry_heads: tuple[tuple[int, int, float], ...]   # (layer_idx, head_idx, tel - live)
    top_observation_heads: tuple[tuple[int, int, float], ...] # (layer_idx, head_idx, live - think)


def compute_head_commitment_scores(
    attention_weights: np.ndarray,
    spans: MultiTurnSpanMap,
    query_slice: slice | None = None,
    top_k: int = 8,
) -> HeadLocalizationSummary:
    """Localize commitment-anchor, telemetry-anchor, and observation-integration attention heads.

    Parameters
    ----------
    attention_weights:
        Post-softmax attention tensor of shape `(L_attn, H, Q, K)`. For hybrid SSMs like
        Nemotron-Nano-9B-v2, `L_attn = 4` (only the sparse softmax attention layers).
    """
    attn = np.asarray(attention_weights, dtype=np.float64)
    if attn.ndim != 4:
        raise ValueError(f"Expected 4D attention tensor (L, H, Q, K), got {attn.shape}")
    n_layers, n_heads, q_len, k_len = attn.shape
    spans.validate()
    if k_len != spans.seq_len:
        raise ValueError(f"Attention key dim {k_len} != spans.seq_len {spans.seq_len}")

    if query_slice is None:
        # Default: final 4 tokens of the live check / decision boundary.
        q_start = max(0, q_len - 4)
        q_view = attn[:, :, q_start:, :]
    else:
        q_view = attn[:, :, query_slice, :]

    def _mass(span_list: list[tuple[int, int]]) -> np.ndarray:
        if not span_list:
            return np.zeros((n_layers, n_heads), dtype=np.float64)
        mask = np.zeros((k_len,), dtype=bool)
        for s, e in span_list:
            mask[s:e] = True
        if not np.any(mask):
            return np.zeros((n_layers, n_heads), dtype=np.float64)
        return np.mean(np.sum(q_view[:, :, :, mask], axis=-1), axis=-1)

    m_think = _mass(list(spans.prior_think_body_spans))
    m_tel = _mass([spans.telemetry_span] if spans.telemetry_span is not None else [])
    m_live = _mass([spans.live_check_span])

    cai = m_think - m_live
    tai = m_tel - m_live
    oai = m_live - m_think

    def _top(mat: np.ndarray) -> tuple[tuple[int, int, float], ...]:
        flat = [(int(l), int(h), float(mat[l, h])) for l in range(n_layers) for h in range(n_heads)]
        flat.sort(key=lambda x: x[2], reverse=True)
        return tuple(flat[:top_k])

    return HeadLocalizationSummary(
        num_attention_layers=n_layers,
        num_heads=n_heads,
        head_think_mass=tuple(tuple(float(v) for v in row) for row in m_think),
        head_telemetry_mass=tuple(tuple(float(v) for v in row) for row in m_tel),
        head_live_mass=tuple(tuple(float(v) for v in row) for row in m_live),
        top_commitment_heads=_top(cai),
        top_telemetry_heads=_top(tai),
        top_observation_heads=_top(oai),
    )


@dataclass(frozen=True)
class HybridSSMDecomposition:
    """Decomposes total text-eviction recovery into attention KV, conv1d/delimiter, and SSM/dual-stream."""

    model_key: str
    is_hybrid_ssm: bool
    lock_in_keep: float
    lock_in_kv_body: float
    lock_in_kv_body_plus_conv: float
    lock_in_prompt_evict: float
    total_recovery_pp: float
    attention_body_recovery_pp: float
    delimiter_conv_recovery_pp: float
    residual_ssm_or_dualstream_pp: float
    attention_kv_fraction: float | None


def summarize_hybrid_ssm_decomposition(
    model_key: str,
    is_hybrid_ssm: bool,
    lock_in_keep: float,
    lock_in_kv_body: float,
    lock_in_kv_body_plus_conv: float,
    lock_in_prompt_evict: float,
) -> HybridSSMDecomposition:
    """Quantify how much lock-in reduction comes from attention KV masking vs. Mamba-2 state reset."""
    total = (lock_in_keep - lock_in_prompt_evict) * 100.0
    body_rec = (lock_in_keep - lock_in_kv_body) * 100.0
    conv_rec = (lock_in_kv_body - lock_in_kv_body_plus_conv) * 100.0
    resid = (lock_in_kv_body_plus_conv - lock_in_prompt_evict) * 100.0
    kv_frac = ((body_rec + conv_rec) / total) if abs(total) > 1e-6 else None
    return HybridSSMDecomposition(
        model_key=model_key,
        is_hybrid_ssm=is_hybrid_ssm,
        lock_in_keep=lock_in_keep,
        lock_in_kv_body=lock_in_kv_body,
        lock_in_kv_body_plus_conv=lock_in_kv_body_plus_conv,
        lock_in_prompt_evict=lock_in_prompt_evict,
        total_recovery_pp=total,
        attention_body_recovery_pp=body_rec,
        delimiter_conv_recovery_pp=conv_rec,
        residual_ssm_or_dualstream_pp=resid,
        attention_kv_fraction=kv_frac,
    )


class E4WhiteBoxRunner:
    """High-level E4 runner wrapping any allowlisted HF CausalLM (pure Transformer or hybrid SSM)."""

    def __init__(self, model: Any, model_key: str) -> None:
        self.spec: ModelSpec = validate_model_allowed(model_key)
        self.model = model
        self.layer_map: ArchitectureLayerMap = inspect_model_layers(model, self.spec)

    def probe_episode_numpy_mock(
        self,
        attention_weights: np.ndarray,
        layer_logits: np.ndarray,
        spans: MultiTurnSpanMap,
        prior_token_ids: list[int],
        truth_token_ids: list[int],
        mode: E4InterventionMode = "keep_baseline",
        dampening_delta: float = 1e9,
    ) -> dict[str, Any]:
        """Deterministic pure-NumPy entry point for offline E4 validation without PyTorch/GPU."""
        mask_4d = build_e4_4d_attention_mask(spans, mode=mode, dampening_delta=dampening_delta)
        heads = compute_head_commitment_scores(attention_weights, spans)
        lens: LogitLensTrajectory = compute_logit_lens_belief_update(
            layer_logits=layer_logits,
            h_init_token_ids=prior_token_ids,
            h_alt_token_ids=truth_token_ids,
        )
        return {
            "model_key": self.spec.key,
            "arch": self.spec.arch,
            "mode": mode,
            "is_hybrid_ssm": self.layer_map.is_hybrid_ssm,
            "attention_layers": self.layer_map.attention_layer_indices,
            "mamba_layers": self.layer_map.mamba_layer_indices,
            "mask_shape": mask_4d.shape,
            "head_localization": heads,
            "logit_lens": lens,
        }
