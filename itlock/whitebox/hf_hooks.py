"""PyTorch/HuggingFace white-box hook harness for pure Transformers & hybrid Mamba-Transformer SSMs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from itlock.models import ModelSpec
from itlock.sgte.policy import SGTEConfig, SGTEDecision, decide_sgte
from itlock.sgte.radix_sim import build_causal_visibility_mask
from itlock.sgte.surprise import SurpriseMetrics, compute_prefill_surprise_from_logits
from itlock.whitebox.metrics import (
    AttentionAllocationSummary,
    LogitLensTrajectory,
    TokenSpanMap,
    compute_attention_allocation,
    compute_logit_lens_belief_update,
)

LayerKind = Literal["attention", "mamba", "mlp", "unknown"]


@dataclass(frozen=True)
class ArchitectureLayerMap:
    """Layer-by-layer breakdown distinguishing KV-attention layers vs. Mamba recurrent layers."""

    model_key: str
    arch_kind: str
    layer_kinds: tuple[LayerKind, ...]
    attention_layer_indices: tuple[int, ...]
    mamba_layer_indices: tuple[int, ...]

    @property
    def is_hybrid_ssm(self) -> bool:
        return len(self.mamba_layer_indices) > 0

    @property
    def kv_mask_covers_all_sequence_mixers(self) -> bool:
        """False for hybrid Mamba-Transformer models where Mamba layers retain recurrent state."""
        return len(self.mamba_layer_indices) == 0


def classify_layer_module(module: Any) -> LayerKind:
    """Classify a transformer/hybrid block module as attention, mamba, or mlp."""
    cls_name = type(module).__name__.lower()
    if "mamba" in cls_name or "ssm" in cls_name:
        return "mamba"
    if hasattr(module, "mixer"):
        mixer_name = type(module.mixer).__name__.lower()
        if "mamba" in mixer_name or "ssm" in mixer_name:
            return "mamba"
        if "attn" in mixer_name or "attention" in mixer_name:
            return "attention"
        if "mlp" in mixer_name:
            return "mlp"
    if hasattr(module, "self_attn") or "attn" in cls_name or "attention" in cls_name:
        return "attention"
    if hasattr(module, "mlp") and not hasattr(module, "self_attn"):
        return "mlp"
    return "unknown"


def inspect_model_layers(model: Any, model_spec: ModelSpec) -> ArchitectureLayerMap:
    """Inspect a HuggingFace CausalLM (or mock model) and classify each decoder block."""
    layers = None
    for attr_chain in [
        ("model", "layers"),
        ("backbone", "layers"),
        ("transformer", "h"),
        ("layers",),
    ]:
        cur = model
        ok = True
        for attr in attr_chain:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and cur is not None:
            layers = list(cur)
            break

    if layers is None:
        raise ValueError(f"Could not locate decoder layers on model type {type(model).__name__}")

    kinds: list[LayerKind] = [classify_layer_module(layer) for layer in layers]
    attn_idx = tuple(i for i, k in enumerate(kinds) if k == "attention")
    mamba_idx = tuple(i for i, k in enumerate(kinds) if k == "mamba")

    return ArchitectureLayerMap(
        model_key=model_spec.key,
        arch_kind=model_spec.arch,
        layer_kinds=tuple(kinds),
        attention_layer_indices=attn_idx,
        mamba_layer_indices=mamba_idx,
    )


def build_4d_dampening_mask_np(
    total_seq_len: int,
    prior_think_span: tuple[int, int] | None,
    dampening_delta: float,
    query_start: int = 0,
    mask_value: float = -1e9,
) -> np.ndarray:
    """Build a 4D additive float attention mask `(1, 1, Q, K)` applying `-dampening_delta` to `<think>`.

    Works identically in pure NumPy (offline tests) and when cast to `torch.Tensor` for
    HuggingFace `attn_implementation="eager"` forward passes.
    """
    base_2d = build_causal_visibility_mask(
        total_seq_len=total_seq_len,
        evicted_spans=[],
        query_start=query_start,
        mask_value=mask_value,
    )
    if prior_think_span is not None and dampening_delta > 0.0:
        s, e = prior_think_span
        s = max(0, s)
        e = min(total_seq_len, e)
        if s < e:
            post_rows = np.arange(query_start, total_seq_len) >= e
            base_2d[post_rows, s:e] -= float(dampening_delta)
    return base_2d[None, None, :, :]


class WhiteBoxHookHarness:
    """White-box mechanistic & zero-extra-pass SGTE harness for 7B–9B HF models.

    Supports:
    1. Free prefill surprise extraction on `<tool_response>` tokens (zero extra forward passes).
    2. Selective 4D visibility-mask KV eviction (`sgte_kv_mask`) AND KV attention-logit
       dampening (`dampening_delta >= 0`) on prior `<think>` spans.
    3. Layer-wise attention allocation (`<tool_response>` vs. prior `<think>`).
    4. Logit-lens belief-update tracking across all decoder layers.
    5. Explicit architectural accounting for hybrid Mamba-Transformer SSMs (Nemotron-Nano-9B-v2):
       reports which layers are KV-masked attention layers vs. Mamba-2 recurrent layers so we
       can directly contrast `kv_mask_only` vs. full text-eviction / SSM state reset.
    """

    def __init__(self, model: Any, model_spec: ModelSpec) -> None:
        self.model = model
        self.model_spec = model_spec
        self.layer_map = inspect_model_layers(model, model_spec)

    def run_prefill_and_sgte(
        self,
        input_ids: Any,
        spans: TokenSpanMap,
        sgte_config: SGTEConfig | None = None,
        capture_attentions: bool = True,
        capture_hidden_states: bool = False,
        dampening_delta: float = 0.0,
    ) -> dict[str, Any]:
        """Run a single forward pass extracting free surprise, SGTE gate, and optional probes.

        Requires `torch` only when invoked on real PyTorch tensors; works on GPU with
        `attn_implementation="eager"` for exact attention capture and 4D additive masks.
        """
        import torch  # type: ignore[import-not-found]

        seq_len = int(input_ids.shape[-1])
        spans.validate(seq_len)

        mask_4d_np = build_4d_dampening_mask_np(
            total_seq_len=seq_len,
            prior_think_span=spans.prior_think_span,
            dampening_delta=dampening_delta,
            query_start=0,
        )
        attn_mask = torch.as_tensor(mask_4d_np, device=input_ids.device, dtype=torch.float32)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_attentions=capture_attentions,
                output_hidden_states=capture_hidden_states,
                use_cache=True,
            )

        logits = outputs.logits[0].detach().float().cpu().numpy()  # (seq_len, vocab)
        ids_np = input_ids[0].detach().cpu().numpy()

        # Next-token prediction for tool_response tokens [r_start .. r_end):
        # logits[t - 1] predicts input_ids[t].
        r_start, r_end = spans.tool_response_span
        pred_start = max(0, r_start - 1)
        pred_end = max(pred_start, r_end - 1)
        tool_pred_logits = logits[pred_start:pred_end]
        tool_target_ids = ids_np[pred_start + 1 : pred_end + 1]

        surprise: SurpriseMetrics = compute_prefill_surprise_from_logits(
            tool_pred_logits=tool_pred_logits,
            tool_target_ids=tool_target_ids,
        )
        decision: SGTEDecision = decide_sgte(
            metrics=surprise,
            prior_think_span=spans.prior_think_span,
            config=sgte_config,
            tool_call_span=spans.tool_call_span,
            tool_obs_span=spans.tool_response_span,
        )

        attn_summary: AttentionAllocationSummary | None = None
        if capture_attentions and getattr(outputs, "attentions", None):
            # Filter out None entries (Mamba layers in hybrid SSMs return None for attentions!).
            valid_attns = [
                a[0].detach().float().cpu().numpy()
                for a in outputs.attentions
                if a is not None
            ]
            if valid_attns:
                # Focus on queries at the end of <tool_response> (Turn-2 decision boundary).
                q_slice = slice(max(0, r_end - 4), r_end)
                stacked = np.stack([a[:, q_slice, :] for a in valid_attns], axis=0)
                attn_summary = compute_attention_allocation(stacked, spans)

        return {
            "surprise": surprise,
            "sgte_decision": decision,
            "attention_summary": attn_summary,
            "past_key_values": getattr(outputs, "past_key_values", None),
            "hidden_states": getattr(outputs, "hidden_states", None) if capture_hidden_states else None,
            "layer_map": self.layer_map,
        }

    def run_logit_lens(
        self,
        hidden_states: Any,
        position: int,
        h_init_token_ids: list[int],
        h_alt_token_ids: list[int],
    ) -> LogitLensTrajectory:
        """Project each decoder layer's hidden state at `position` through norm + lm_head."""
        import torch  # type: ignore[import-not-found]

        lm_head = self.model.get_output_embeddings()
        norm = None
        for chain in [("model", "norm"), ("backbone", "norm_f"), ("transformer", "ln_f")]:
            cur = self.model
            ok = True
            for attr in chain:
                if hasattr(cur, attr):
                    cur = getattr(cur, attr)
                else:
                    ok = False
                    break
            if ok and cur is not None:
                norm = cur
                break

        layer_logits_list = []
        # Skip index 0 (input embeddings) if hidden_states includes embeddings + L layers.
        states = list(hidden_states[1:]) if len(hidden_states) > 1 else list(hidden_states)
        with torch.no_grad():
            for h in states:
                vec = h[:, position, :]
                if norm is not None:
                    vec = norm(vec)
                logits_l = lm_head(vec)[0].detach().float().cpu().numpy()
                layer_logits_list.append(logits_l)

        return compute_logit_lens_belief_update(
            layer_logits=np.stack(layer_logits_list, axis=0),
            h_init_token_ids=h_init_token_ids,
            h_alt_token_ids=h_alt_token_ids,
        )
