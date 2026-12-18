"""Surprise-Gated Thought Eviction (SGTE) policy and calibration utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from itlock.sgte.surprise import SurpriseMetrics

SurpriseSignalName = Literal["mean_nll", "max_window_nll", "p90_nll", "composite_surprise"]


@dataclass(frozen=True)
class SGTEConfig:
    """Configuration for Surprise-Gated Thought Eviction."""

    threshold_tau: float = 2.2
    signal: SurpriseSignalName = "composite_surprise"
    min_think_tokens_to_evict: int = 16
    preserve_verified_tool_spans: bool = True


@dataclass(frozen=True)
class SGTEDecision:
    """Output of the zero-extra-pass SGTE gate on a single tool observation."""

    evict_prior_think: bool
    signal_name: SurpriseSignalName
    surprise_value: float
    threshold_tau: float
    margin: float
    evicted_span: tuple[int, int] | None
    preserved_tool_call_span: tuple[int, int] | None
    preserved_tool_obs_span: tuple[int, int] | None


def extract_signal_value(metrics: SurpriseMetrics, signal: SurpriseSignalName) -> float:
    return float(getattr(metrics, signal))


def decide_sgte(
    metrics: SurpriseMetrics,
    prior_think_span: tuple[int, int] | None,
    config: SGTEConfig | None = None,
    tool_call_span: tuple[int, int] | None = None,
    tool_obs_span: tuple[int, int] | None = None,
) -> SGTEDecision:
    """Decide whether to keep or evict/mask ONLY the invalidated pre-tool `<think>` KV span.

    Invariant: `tool_call_span` and `tool_obs_span` are NEVER evicted—only the speculative
    pre-tool `<think>` span is masked/evicted when `surprise_value > threshold_tau`.
    """
    cfg = config or SGTEConfig()
    val = extract_signal_value(metrics, cfg.signal)
    margin = val - cfg.threshold_tau

    if prior_think_span is None:
        return SGTEDecision(
            evict_prior_think=False,
            signal_name=cfg.signal,
            surprise_value=val,
            threshold_tau=cfg.threshold_tau,
            margin=margin,
            evicted_span=None,
            preserved_tool_call_span=tool_call_span,
            preserved_tool_obs_span=tool_obs_span,
        )

    span_len = max(0, prior_think_span[1] - prior_think_span[0])
    should_evict = (val > cfg.threshold_tau) and (span_len >= cfg.min_think_tokens_to_evict)
    return SGTEDecision(
        evict_prior_think=should_evict,
        signal_name=cfg.signal,
        surprise_value=val,
        threshold_tau=cfg.threshold_tau,
        margin=margin,
        evicted_span=prior_think_span if should_evict else None,
        preserved_tool_call_span=tool_call_span,
        preserved_tool_obs_span=tool_obs_span,
    )


def calibrate_threshold_tau(
    confirming_surprises: list[float] | np.ndarray,
    refuting_surprises: list[float] | np.ndarray,
) -> tuple[float, float]:
    """Select an optimal scalar threshold tau maximizing balanced accuracy (Youden's J).

    Used strictly on a held-out calibration split (never evaluated on the same items).
    Returns `(best_tau, balanced_accuracy)`.
    """
    c = np.asarray(confirming_surprises, dtype=np.float64)
    r = np.asarray(refuting_surprises, dtype=np.float64)
    if c.size == 0 or r.size == 0:
        raise ValueError("Both confirming and refuting surprise arrays must be non-empty.")

    all_vals = np.unique(np.concatenate([c, r]))
    if all_vals.size == 1:
        return float(all_vals[0]), 0.5

    midpoints = 0.5 * (all_vals[:-1] + all_vals[1:])
    best_tau = float(midpoints[0])
    best_bacc = -1.0
    for tau in midpoints:
        tnr = float(np.mean(c <= tau))
        tpr = float(np.mean(r > tau))
        bacc = 0.5 * (tnr + tpr)
        if bacc > best_bacc:
            best_bacc = bacc
            best_tau = float(tau)
    return best_tau, best_bacc
