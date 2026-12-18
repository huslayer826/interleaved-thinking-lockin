"""Paired statistical estimators, 95% bootstrap CIs, and Stage-1 Go/No-Go gate evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and percentile 95% confidence interval from paired bootstrap."""

    mean: float
    ci_low: float
    ci_high: float
    n: int

    @property
    def excludes_zero_positive(self) -> bool:
        return self.ci_low > 0.0

    @property
    def excludes_zero_negative(self) -> bool:
        return self.ci_high < 0.0


def paired_bootstrap_ci(
    diffs: Iterable[float],
    n_resamples: int = 5000,
    alpha: float = 0.05,
    seed: int = 202701,
) -> BootstrapCI:
    """Compute paired bootstrap mean and `(1 - alpha)` confidence interval."""
    arr = np.asarray(list(diffs), dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        raise ValueError("Cannot compute bootstrap CI on empty array.")
    mean_val = float(np.mean(arr))
    if n == 1:
        return BootstrapCI(mean=mean_val, ci_low=mean_val, ci_high=mean_val, n=1)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return BootstrapCI(mean=mean_val, ci_low=lo, ci_high=hi, n=n)


@dataclass(frozen=True)
class ModelStage1Summary:
    """Per-model paired Stage-1 statistics with natural-ending shares and 95% CIs."""

    model_key: str
    family: str
    n_pairs: int
    # Accuracy by (condition, arm)
    acc_keep_confirm: float
    acc_strip_confirm: float
    acc_keep_refute: float
    acc_strip_refute: float
    acc_third_party_refute: float
    acc_sgte_confirm: float
    acc_sgte_refute: float
    acc_keep_mixed: float
    acc_strip_mixed: float
    acc_sgte_mixed: float
    # Lock-in rate on refuting turns
    lockin_keep_refute: float
    lockin_strip_refute: float
    lockin_third_party_refute: float
    lockin_sgte_refute: float
    # Natural-ending share (non-truncated EOS) in every cell
    natural_ending_rates: dict[str, float]
    # Primary paired estimands with 95% CIs
    delta_confirm_keep_minus_strip: BootstrapCI
    delta_refute_strip_minus_keep: BootstrapCI
    delta_double_dissociation: BootstrapCI
    delta_self_authorship: BootstrapCI
    delta_sgte_vs_keep_mixed: BootstrapCI
    delta_sgte_vs_strip_mixed: BootstrapCI
    # KV footprint comparison (SGTE vs keep_think)
    mean_kv_reduction_ratio: float
    # Optional causal dampening check (delta recovery when dampening <think> KV logits)
    kv_dampening_recovery_gain: float | None = None

    @property
    def passes_double_dissociation(self) -> bool:
        return (
            self.delta_confirm_keep_minus_strip.mean > 0.0
            and self.delta_refute_strip_minus_keep.mean > 0.0
            and self.delta_double_dissociation.excludes_zero_positive
        )

    @property
    def passes_self_authorship_or_causal(self) -> bool:
        self_ok = self.delta_self_authorship.excludes_zero_positive
        causal_ok = (self.kv_dampening_recovery_gain is not None) and (
            self.kv_dampening_recovery_gain > 0.0
        )
        return self_ok or causal_ok

    @property
    def passes_sgte_pareto(self) -> bool:
        return (
            self.delta_sgte_vs_keep_mixed.mean > 0.0
            and self.delta_sgte_vs_strip_mixed.mean > 0.0
            and self.mean_kv_reduction_ratio > 0.0
        )


@dataclass(frozen=True)
class Stage1GateVerdict:
    """Automated Stage-1 GO / NO-GO gate evaluation across model families."""

    decision: str  # "GO" or "NO-GO"
    families_passing_dd: tuple[str, ...]
    families_passing_self_or_causal: tuple[str, ...]
    families_passing_sgte: tuple[str, ...]
    criterion_1_dd_ge_3_families: bool
    criterion_2_self_or_causal: bool
    criterion_3_sgte_beats_both: bool
    min_natural_ending_rate: float
    warnings: tuple[str, ...]


def evaluate_stage1_gate(
    summaries: list[ModelStage1Summary],
    min_families_dd: int = 3,
    min_natural_ending_warn: float = 0.90,
) -> Stage1GateVerdict:
    """Apply the pre-registered Stage-1 GO / NO-GO kill-gate criteria."""
    dd_fams = sorted({s.family for s in summaries if s.passes_double_dissociation})
    self_fams = sorted({s.family for s in summaries if s.passes_self_authorship_or_causal})
    sgte_fams = sorted({s.family for s in summaries if s.passes_sgte_pareto})

    all_ne = [v for s in summaries for v in s.natural_ending_rates.values()]
    min_ne = min(all_ne) if all_ne else 0.0

    c1 = len(dd_fams) >= min_families_dd
    c2 = len(self_fams) >= 1
    c3 = len(sgte_fams) >= min(len({s.family for s in summaries}), min_families_dd) and len(sgte_fams) >= 1

    warnings: list[str] = []
    if min_ne < min_natural_ending_warn:
        warnings.append(
            f"Minimum natural-ending rate across cells is {min_ne:.3f} (< {min_natural_ending_warn:.2f}); "
            "investigate max_tokens truncation before interpreting behavioral failure."
        )

    decision = "GO" if (c1 and c2 and c3) else "NO-GO"
    return Stage1GateVerdict(
        decision=decision,
        families_passing_dd=tuple(dd_fams),
        families_passing_self_or_causal=tuple(self_fams),
        families_passing_sgte=tuple(sgte_fams),
        criterion_1_dd_ge_3_families=c1,
        criterion_2_self_or_causal=c2,
        criterion_3_sgte_beats_both=c3,
        min_natural_ending_rate=min_ne,
        warnings=tuple(warnings),
    )
