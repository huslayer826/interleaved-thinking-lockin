"""Radix-compatible 4D KV visibility mask construction and KV-memory Pareto accounting."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def build_causal_visibility_mask(
    total_seq_len: int,
    evicted_spans: list[tuple[int, int]],
    query_start: int = 0,
    mask_value: float = -1e9,
) -> np.ndarray:
    """Build a 2D additive attention mask of shape `(Q, K)` compatible with radix prefix caches.

    Tokens at query positions `q >= query_start` can attend causally to all keys `k <= q`,
    EXCEPT keys inside `evicted_spans` (specifically invalidated pre-tool `<think>` spans).
    Because the physical prefix token sequence is NOT rewritten, upstream radix-tree prefix
    blocks remain valid and shareable across requests!

    Invariant: A query token at position `q` NEVER masks out keys after `evicted_span`
    (such as `<tool_call>` and `<tool_response>`), nor system/user prompt keys before it.
    """
    if total_seq_len <= 0:
        raise ValueError("total_seq_len must be positive.")
    if not (0 <= query_start < total_seq_len):
        raise ValueError(f"query_start={query_start} out of range for total_seq_len={total_seq_len}")

    q_len = total_seq_len - query_start
    mask = np.zeros((q_len, total_seq_len), dtype=np.float32)

    # Standard causal upper-triangular mask for queries [query_start .. total_seq_len - 1].
    q_indices = np.arange(query_start, total_seq_len)[:, None]
    k_indices = np.arange(total_seq_len)[None, :]
    mask[k_indices > q_indices] = mask_value

    # Mask out evicted speculative <think> key positions for all post-eviction queries.
    for start, end in evicted_spans:
        s = max(0, start)
        e = min(total_seq_len, end)
        if s >= e:
            continue
        # Only mask for queries strictly after the evicted span (Turn-2 decoding).
        post_evict_rows = np.arange(query_start, total_seq_len) >= e
        mask[post_evict_rows, s:e] = mask_value

    return mask


@dataclass(frozen=True)
class KVMemoryAccounting:
    """Analytical KV-cache token & prefix-reuse accounting for Pareto comparisons."""

    condition: str
    active_kv_tokens: int
    evicted_kv_tokens: int
    prefix_reused_tokens: int
    prefix_recomputed_tokens: int
    extra_forward_passes: int
    kv_reduction_ratio: float


def estimate_kv_accounting(
    prompt_tokens: int,
    think_tokens: int,
    tool_call_tokens: int,
    tool_obs_tokens: int,
    condition: str,
    sgte_evict: bool = False,
) -> KVMemoryAccounting:
    """Compare active KV footprint and prefix reuse across keep_think, strip_think, and SGTE."""
    base_total = prompt_tokens + think_tokens + tool_call_tokens + tool_obs_tokens
    if base_total <= 0:
        raise ValueError("Total tokens must be positive.")

    if condition == "keep_think":
        return KVMemoryAccounting(
            condition=condition,
            active_kv_tokens=base_total,
            evicted_kv_tokens=0,
            prefix_reused_tokens=prompt_tokens + think_tokens + tool_call_tokens,
            prefix_recomputed_tokens=tool_obs_tokens,
            extra_forward_passes=0,
            kv_reduction_ratio=0.0,
        )

    if condition == "strip_think":
        # Text stripping breaks prefix cache right after prompt_tokens, forcing recompute of tool_call!
        active = prompt_tokens + tool_call_tokens + tool_obs_tokens
        return KVMemoryAccounting(
            condition=condition,
            active_kv_tokens=active,
            evicted_kv_tokens=think_tokens,
            prefix_reused_tokens=prompt_tokens,
            prefix_recomputed_tokens=tool_call_tokens + tool_obs_tokens,
            extra_forward_passes=0,
            kv_reduction_ratio=think_tokens / float(base_total),
        )

    if condition == "sgte_text":
        if not sgte_evict:
            return KVMemoryAccounting(
                condition=condition,
                active_kv_tokens=base_total,
                evicted_kv_tokens=0,
                prefix_reused_tokens=prompt_tokens + think_tokens + tool_call_tokens,
                prefix_recomputed_tokens=tool_obs_tokens,
                extra_forward_passes=0,
                kv_reduction_ratio=0.0,
            )
        active = prompt_tokens + tool_call_tokens + tool_obs_tokens
        return KVMemoryAccounting(
            condition=condition,
            active_kv_tokens=active,
            evicted_kv_tokens=think_tokens,
            prefix_reused_tokens=prompt_tokens,
            prefix_recomputed_tokens=tool_call_tokens + tool_obs_tokens,
            extra_forward_passes=0,
            kv_reduction_ratio=think_tokens / float(base_total),
        )

    if condition == "sgte_kv_mask":
        # Zero-extra-pass visibility mask: reuses FULL pre-tool prefix during prefill of tool_obs,
        # then drops/masks only the speculative <think> KV span during Turn-2 generation!
        evicted = think_tokens if sgte_evict else 0
        active = base_total - evicted
        return KVMemoryAccounting(
            condition=condition,
            active_kv_tokens=active,
            evicted_kv_tokens=evicted,
            prefix_reused_tokens=prompt_tokens + think_tokens + tool_call_tokens,
            prefix_recomputed_tokens=tool_obs_tokens,
            extra_forward_passes=0,
            kv_reduction_ratio=evicted / float(base_total),
        )

    raise ValueError(f"Unsupported condition for KV accounting: {condition}")
