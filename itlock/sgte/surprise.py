"""Zero-extra-pass token-level surprise computation on <tool_response> during mandatory prefill."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SurpriseMetrics:
    """Free surprise statistics extracted from the mandatory prefill logits of `<tool_response>`."""

    num_tool_tokens: int
    mean_nll: float
    p90_nll: float
    max_window_nll: float
    mean_entropy: float
    entropy_jump: float
    composite_surprise: float
    token_nlls: tuple[float, ...]
    token_entropies: tuple[float, ...]


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    max_v = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - max_v
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def compute_prefill_surprise_from_logits(
    tool_pred_logits: np.ndarray,
    tool_target_ids: np.ndarray,
    baseline_entropy: float | None = None,
    window_size: int = 8,
    alpha_window: float = 0.35,
    beta_entropy: float = 0.15,
) -> SurpriseMetrics:
    """Compute exact token-level NLL and entropy surprise from mandatory prefill logits.

    Zero extra forward passes: during standard Turn-2 prefill of `<tool_response>` tokens
    conditioned on the pre-tool KV cache `[prompt, <think>, <tool_call>]`, the model already
    computes next-token logits `tool_pred_logits[t]` predicting `tool_target_ids[t]`.

    Parameters
    ----------
    tool_pred_logits:
        Float array of shape `(T_tool, V)` containing logits predicting each token in
        `<tool_response>` (i.e., shifted by 1 from the concatenated prefill logits).
    tool_target_ids:
        Integer array of shape `(T_tool,)` containing ground-truth token IDs of `<tool_response>`.
    baseline_entropy:
        Optional baseline predictive entropy from the pre-tool context (e.g., mean entropy of
        the last tokens of `<tool_call>`). If omitted, defaults to the 25th-percentile entropy
        within `<tool_response>` so `entropy_jump >= 0` measures unexpected local spikes.
    window_size:
        Sliding window width for `max_window_nll` (captures localized refutation phrases even
        inside long JSON boilerplate!).
    """
    logits = np.asarray(tool_pred_logits, dtype=np.float64)
    targets = np.asarray(tool_target_ids, dtype=np.int64)
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits (T, V), got shape {logits.shape}")
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError(
            f"Target shape {targets.shape} does not match logits length {logits.shape[0]}"
        )
    t_len = int(targets.shape[0])
    if t_len == 0:
        return SurpriseMetrics(
            num_tool_tokens=0,
            mean_nll=0.0,
            p90_nll=0.0,
            max_window_nll=0.0,
            mean_entropy=0.0,
            entropy_jump=0.0,
            composite_surprise=0.0,
            token_nlls=(),
            token_entropies=(),
        )

    log_probs = _log_softmax_np(logits)
    probs = np.exp(log_probs)
    nlls = -log_probs[np.arange(t_len), targets]
    entropies = -np.sum(probs * log_probs, axis=-1)

    mean_nll = float(np.mean(nlls))
    p90_nll = float(np.percentile(nlls, 90))

    w = max(1, min(window_size, t_len))
    cumsum = np.concatenate([[0.0], np.cumsum(nlls)])
    window_means = (cumsum[w:] - cumsum[:-w]) / float(w)
    max_window_nll = float(np.max(window_means))

    mean_ent = float(np.mean(entropies))
    ref_ent = float(baseline_entropy) if baseline_entropy is not None else float(np.percentile(entropies, 25))
    entropy_jump = max(0.0, mean_ent - ref_ent)

    composite = (
        (1.0 - alpha_window) * mean_nll
        + alpha_window * max_window_nll
        + beta_entropy * entropy_jump
    )

    return SurpriseMetrics(
        num_tool_tokens=t_len,
        mean_nll=mean_nll,
        p90_nll=p90_nll,
        max_window_nll=max_window_nll,
        mean_entropy=mean_ent,
        entropy_jump=entropy_jump,
        composite_surprise=float(composite),
        token_nlls=tuple(float(x) for x in nlls),
        token_entropies=tuple(float(x) for x in entropies),
    )


def compute_contrastive_surprise_from_logprobs(
    keep_logprobs: list[float] | np.ndarray,
    strip_logprobs: list[float] | np.ndarray,
    window_size: int = 8,
    alpha_window: float = 0.35,
) -> SurpriseMetrics:
    """Compute format-invariant Contrastive Surprise (negative PMI): NLL_keep - NLL_strip.

    For each aligned `<tool_response>` token i:
        delta_nll[i] = (-keep_lp[i]) - (-strip_lp[i]) = strip_lp[i] - keep_lp[i].

    Intrinsic surface entropy (JSON escaping, hashes, boilerplate syntax) cancels out identically:
      - Positive delta_nll -> prior `<think>` made the observation LESS probable (contradiction).
      - Negative delta_nll -> prior `<think>` predicted the observation (confirmation).
    """
    kp = np.asarray(keep_logprobs, dtype=np.float64)
    sp = np.asarray(strip_logprobs, dtype=np.float64)
    t_len = int(min(kp.size, sp.size))
    if t_len == 0:
        return SurpriseMetrics(
            num_tool_tokens=0,
            mean_nll=0.0,
            p90_nll=0.0,
            max_window_nll=0.0,
            mean_entropy=0.0,
            entropy_jump=0.0,
            composite_surprise=0.0,
            token_nlls=(),
            token_entropies=(),
        )

    # Tail-align if a single boundary BPE merge differs at the prefix edge.
    kp_aligned = kp[-t_len:]
    sp_aligned = sp[-t_len:]
    deltas = (-kp_aligned) - (-sp_aligned)

    mean_delta = float(np.mean(deltas))
    p90_delta = float(np.percentile(deltas, 90))
    w = max(1, min(window_size, t_len))
    cumsum = np.concatenate([[0.0], np.cumsum(deltas)])
    window_means = (cumsum[w:] - cumsum[:-w]) / float(w)
    max_window_delta = float(np.max(window_means))
    composite = (1.0 - alpha_window) * mean_delta + alpha_window * max_window_delta

    return SurpriseMetrics(
        num_tool_tokens=t_len,
        mean_nll=mean_delta,
        p90_nll=p90_delta,
        max_window_nll=max_window_delta,
        mean_entropy=0.0,
        entropy_jump=0.0,
        composite_surprise=float(composite),
        token_nlls=tuple(float(x) for x in deltas),
        token_entropies=(),
    )


def compute_prefill_surprise_from_logprobs(
    token_logprobs: list[float] | np.ndarray,
    token_entropies: list[float] | np.ndarray | None = None,
    baseline_entropy: float | None = None,
    window_size: int = 8,
    alpha_window: float = 0.35,
    beta_entropy: float = 0.15,
) -> SurpriseMetrics:
    """Fast path when inference engine (e.g., vLLM prompt_logprobs) returns per-token logprobs."""
    lp = np.asarray(token_logprobs, dtype=np.float64)
    if lp.size == 0:
        return SurpriseMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, (), ())
    nlls = -lp
    t_len = int(nlls.size)
    mean_nll = float(np.mean(nlls))
    p90_nll = float(np.percentile(nlls, 90))
    w = max(1, min(window_size, t_len))
    cumsum = np.concatenate([[0.0], np.cumsum(nlls)])
    max_window_nll = float(np.max((cumsum[w:] - cumsum[:-w]) / float(w)))

    if token_entropies is not None:
        ent = np.asarray(token_entropies, dtype=np.float64)
        mean_ent = float(np.mean(ent))
        ref_ent = float(baseline_entropy) if baseline_entropy is not None else float(np.percentile(ent, 25))
        ent_jump = max(0.0, mean_ent - ref_ent)
        ent_tuple = tuple(float(x) for x in ent)
    else:
        mean_ent = 0.0
        ent_jump = 0.0
        ent_tuple = ()

    composite = (
        (1.0 - alpha_window) * mean_nll
        + alpha_window * max_window_nll
        + beta_entropy * ent_jump
    )
    return SurpriseMetrics(
        num_tool_tokens=t_len,
        mean_nll=mean_nll,
        p90_nll=p90_nll,
        max_window_nll=max_window_nll,
        mean_entropy=mean_ent,
        entropy_jump=ent_jump,
        composite_surprise=float(composite),
        token_nlls=tuple(float(x) for x in nlls),
        token_entropies=ent_tuple,
    )
