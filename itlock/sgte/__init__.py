"""Surprise-Gated Thought Eviction (SGTE) package."""

from itlock.sgte.policy import (
    SGTEConfig,
    SGTEDecision,
    SurpriseSignalName,
    calibrate_threshold_tau,
    decide_sgte,
    extract_signal_value,
)
from itlock.sgte.radix_sim import (
    KVMemoryAccounting,
    build_causal_visibility_mask,
    estimate_kv_accounting,
)
from itlock.sgte.surprise import (
    SurpriseMetrics,
    compute_contrastive_surprise_from_logprobs,
    compute_prefill_surprise_from_logits,
    compute_prefill_surprise_from_logprobs,
)

__all__ = [
    "KVMemoryAccounting",
    "SGTEConfig",
    "SGTEDecision",
    "SurpriseMetrics",
    "SurpriseSignalName",
    "build_causal_visibility_mask",
    "calibrate_threshold_tau",
    "compute_contrastive_surprise_from_logprobs",
    "compute_prefill_surprise_from_logits",
    "compute_prefill_surprise_from_logprobs",
    "decide_sgte",
    "estimate_kv_accounting",
    "extract_signal_value",
]
