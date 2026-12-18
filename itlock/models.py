"""Model registry, architecture metadata, strict Qwen ban, and GPU capability guards."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

ArchKind = Literal["transformer", "hybrid_mamba_transformer"]
StageTier = Literal["stage1", "stage2"]

_BANNED_PATTERN = re.compile(r"(qwen|qwq|tongyi)", re.IGNORECASE)


class BannedModelError(ValueError):
    """Raised when a banned or non-allowlisted model (e.g. any Qwen derivative) is requested."""


class UnsupportedGPUError(RuntimeError):
    """Raised when GPU compute capability is below Ampere (SM 8.0)."""


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for an allowlisted open-weight reasoning model."""

    key: str
    hf_id: str
    family: str
    params_b: float
    arch: ArchKind
    stage_tier: StageTier
    think_open: str = "<think>"
    think_close: str = "</think>"
    supports_native_effort: bool = False
    whitebox_stage1_target: bool = False
    min_gpus_a40: int = 1
    trust_remote_code: bool = False


ALLOWED_MODELS: dict[str, ModelSpec] = {
    "olmo-3-7b-think": ModelSpec(
        key="olmo-3-7b-think",
        hf_id="allenai/Olmo-3-7B-Think",
        family="olmo3",
        params_b=7.0,
        arch="transformer",
        stage_tier="stage1",
        whitebox_stage1_target=True,
        min_gpus_a40=1,
    ),
    "olmo-3-32b-think": ModelSpec(
        key="olmo-3-32b-think",
        hf_id="allenai/Olmo-3-32B-Think",
        family="olmo3",
        params_b=32.0,
        arch="transformer",
        stage_tier="stage2",
        min_gpus_a40=2,
    ),
    "r1-distill-llama-8b": ModelSpec(
        key="r1-distill-llama-8b",
        hf_id="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        family="r1_llama",
        params_b=8.0,
        arch="transformer",
        stage_tier="stage1",
        whitebox_stage1_target=True,
        min_gpus_a40=1,
    ),
    "r1-distill-llama-70b": ModelSpec(
        key="r1-distill-llama-70b",
        hf_id="deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
        family="r1_llama",
        params_b=70.0,
        arch="transformer",
        stage_tier="stage2",
        min_gpus_a40=4,
    ),
    "nemotron-nano-9b-v2": ModelSpec(
        key="nemotron-nano-9b-v2",
        hf_id="nvidia/NVIDIA-Nemotron-Nano-9B-v2",
        family="nemotron",
        params_b=9.0,
        arch="hybrid_mamba_transformer",
        stage_tier="stage1",
        whitebox_stage1_target=True,
        min_gpus_a40=1,
        trust_remote_code=True,
    ),
    "nemotron-super-49b": ModelSpec(
        key="nemotron-super-49b",
        hf_id="nvidia/Llama-3.3-Nemotron-Super-49B-v1.5",
        family="nemotron",
        params_b=49.0,
        arch="transformer",
        stage_tier="stage2",
        min_gpus_a40=4,
        trust_remote_code=True,
    ),
    "phi-4-reasoning": ModelSpec(
        key="phi-4-reasoning",
        hf_id="microsoft/Phi-4-reasoning",
        family="phi4",
        params_b=14.0,
        arch="transformer",
        stage_tier="stage1",
        whitebox_stage1_target=False,
        min_gpus_a40=1,
    ),
    "gpt-oss-20b": ModelSpec(
        key="gpt-oss-20b",
        hf_id="openai/gpt-oss-20b",
        family="gpt_oss",
        params_b=20.0,
        arch="transformer",
        stage_tier="stage1",
        think_open="<|channel|>analysis<|message|>",
        think_close="<|end|>",
        supports_native_effort=True,
        min_gpus_a40=1,
    ),
    "gpt-oss-120b": ModelSpec(
        key="gpt-oss-120b",
        hf_id="openai/gpt-oss-120b",
        family="gpt_oss",
        params_b=120.0,
        arch="transformer",
        stage_tier="stage2",
        think_open="<|channel|>analysis<|message|>",
        think_close="<|end|>",
        supports_native_effort=True,
        min_gpus_a40=4,
    ),
    "magistral-small-2509": ModelSpec(
        key="magistral-small-2509",
        hf_id="mistralai/Magistral-Small-2509",
        family="magistral",
        params_b=24.0,
        arch="transformer",
        stage_tier="stage2",
        think_open="[THINK]",
        think_close="[/THINK]",
        min_gpus_a40=2,
    ),
}

_HF_ID_TO_KEY: dict[str, str] = {spec.hf_id.lower(): k for k, spec in ALLOWED_MODELS.items()}


def assert_not_qwen(identifier: str) -> None:
    """Strictly forbid Qwen and all Qwen derivatives/distillates everywhere."""
    if _BANNED_PATTERN.search(identifier):
        raise BannedModelError(
            f"Model '{identifier}' violates strict project policy: Qwen and all Qwen derivatives are banned."
        )


def validate_model_allowed(model_key_or_hf_id: str) -> ModelSpec:
    """Validate that a model is not Qwen and belongs to the allowlisted open-weight families."""
    assert_not_qwen(model_key_or_hf_id)
    raw = model_key_or_hf_id.strip()
    if raw in ALLOWED_MODELS:
        return ALLOWED_MODELS[raw]
    lower = raw.lower()
    if lower in _HF_ID_TO_KEY:
        return ALLOWED_MODELS[_HF_ID_TO_KEY[lower]]
    raise BannedModelError(
        f"Model '{model_key_or_hf_id}' is not in the allowlisted model registry. "
        f"Allowed keys: {sorted(ALLOWED_MODELS.keys())}"
    )


def get_model_spec(model_key_or_hf_id: str) -> ModelSpec:
    """Alias for validate_model_allowed."""
    return validate_model_allowed(model_key_or_hf_id)


def stage1_models() -> list[ModelSpec]:
    """Return the 5 Stage-1 models spanning 5 distinct non-Qwen families."""
    return [m for m in ALLOWED_MODELS.values() if m.stage_tier == "stage1"]


def assert_ampere_or_newer(
    device_index: int = 0,
    capability_override: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Verify CUDA compute capability >= 8.0 (Ampere/A40/A100+); fail cleanly on Titan/pre-Ampere.

    Parameters
    ----------
    device_index:
        CUDA device index to query when `capability_override` is None.
    capability_override:
        Optional `(major, minor)` tuple used for deterministic unit tests without a GPU.
    """
    if capability_override is not None:
        major, minor = capability_override
    else:
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise UnsupportedGPUError("PyTorch is required to inspect CUDA compute capability.") from exc
        if not torch.cuda.is_available():
            raise UnsupportedGPUError("CUDA is not available; refusing to run GPU evaluation on CPU.")
        major, minor = torch.cuda.get_device_capability(device_index)

    if major < 8:
        raise UnsupportedGPUError(
            f"GPU compute capability {major}.{minor} < 8.0 (pre-Ampere/Titan). Exiting cleanly."
        )
    return (major, minor)
