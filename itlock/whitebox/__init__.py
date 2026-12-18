"""White-box PyTorch/HuggingFace mechanistic probing and causal intervention package."""

from itlock.whitebox.hf_hooks import (
    ArchitectureLayerMap,
    LayerKind,
    WhiteBoxHookHarness,
    build_4d_dampening_mask_np,
    classify_layer_module,
    inspect_model_layers,
)
from itlock.whitebox.metrics import (
    AttentionAllocationSummary,
    LogitLensTrajectory,
    TokenSpanMap,
    apply_kv_logit_dampening,
    compute_attention_allocation,
    compute_logit_lens_belief_update,
)

__all__ = [
    "ArchitectureLayerMap",
    "AttentionAllocationSummary",
    "LayerKind",
    "LogitLensTrajectory",
    "TokenSpanMap",
    "WhiteBoxHookHarness",
    "apply_kv_logit_dampening",
    "build_4d_dampening_mask_np",
    "classify_layer_module",
    "compute_attention_allocation",
    "compute_logit_lens_belief_update",
    "inspect_model_layers",
]
