"""Tests for model allowlist, strict Qwen ban, architecture metadata, and GPU CC >= 8 guard."""

import pytest

from itlock.models import (
    ALLOWED_MODELS,
    BannedModelError,
    UnsupportedGPUError,
    assert_ampere_or_newer,
    assert_not_qwen,
    stage1_models,
    validate_model_allowed,
)


@pytest.mark.parametrize(
    "bad_id",
    [
        "Qwen/Qwen3-8B",
        "qwen2.5-72b-instruct",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "QwQ-32B-Preview",
        "Tongyi-DeepResearch-30B",
        "some-custom-QWEN-finetune",
    ],
)
def test_qwen_banned_everywhere(bad_id: str) -> None:
    with pytest.raises(BannedModelError):
        assert_not_qwen(bad_id)
    with pytest.raises(BannedModelError):
        validate_model_allowed(bad_id)


def test_allowed_registry_has_no_qwen_and_four_plus_families() -> None:
    families = set()
    large_models = []
    hybrid_models = []
    for key, spec in ALLOWED_MODELS.items():
        assert_not_qwen(key)
        assert_not_qwen(spec.hf_id)
        assert_not_qwen(spec.family)
        families.add(spec.family)
        if spec.params_b >= 32.0:
            large_models.append(key)
        if spec.arch == "hybrid_mamba_transformer":
            hybrid_models.append(key)
    assert len(families) >= 5
    assert len(large_models) >= 4
    assert "nemotron-nano-9b-v2" in hybrid_models


def test_stage1_models_span_five_families() -> None:
    s1 = stage1_models()
    assert len(s1) == 5
    assert len({m.family for m in s1}) == 5
    assert validate_model_allowed("allenai/Olmo-3-7B-Think").key == "olmo-3-7b-think"
    assert validate_model_allowed("nvidia/NVIDIA-Nemotron-Nano-9B-v2").arch == "hybrid_mamba_transformer"


def test_gpu_compute_capability_guard() -> None:
    assert assert_ampere_or_newer(capability_override=(8, 6)) == (8, 6)
    assert assert_ampere_or_newer(capability_override=(8, 0)) == (8, 0)
    assert assert_ampere_or_newer(capability_override=(9, 0)) == (9, 0)

    # Pre-Ampere / Titan cards (e.g., SM 6.1, 7.0, 7.5) must fail cleanly.
    for cc in [(6, 1), (7, 0), (7, 5)]:
        with pytest.raises(UnsupportedGPUError):
            assert_ampere_or_newer(capability_override=cc)
