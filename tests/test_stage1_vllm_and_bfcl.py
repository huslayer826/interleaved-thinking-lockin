"""Offline unit tests for Stage-1 vLLM utilities, out-of-sample SGTE, and BFCL-v3 verifier."""

from itlock.benchmark import build_stage1_benchmark
from itlock.benchmark.bfcl_multiturn import (
    extract_bfcl_calls,
    normalize_python_call,
    score_bfcl_turn2,
)
from itlock.eval.runner import DeterministicMockBackend, run_stage1_for_model
from itlock.eval.vllm_backend import (
    compute_auroc,
    evaluate_out_of_sample_sgte,
    extract_tool_response_logprobs_from_vllm,
    normalize_harmony_interleaved_prompt,
    stratified_calibration_split,
)
from itlock.trace import parse_reasoning_output


def test_auroc_and_stratified_calibration_split() -> None:
    assert compute_auroc([0.5, 1.0, 1.2], [2.5, 3.0, 3.5]) == 1.0
    assert compute_auroc([2.5, 3.0], [0.5, 1.0]) == 0.0

    eps = build_stage1_benchmark()
    cal_ids, eval_ids = stratified_calibration_split(eps, cal_per_domain=8)
    assert len(cal_ids) == 32
    assert len(eval_ids) == 224
    assert cal_ids.isdisjoint(eval_ids)


def test_out_of_sample_sgte_strict_pareto_win() -> None:
    eps = build_stage1_benchmark()
    backend = DeterministicMockBackend(
        seed=202701,
        p_confirm_keep=0.94,
        p_confirm_strip=0.70,
        p_refute_keep=0.45,
        p_refute_strip=0.88,
        p_refute_third_party=0.80,
        natural_ending_prob=1.0,
    )
    recs, _ = run_stage1_for_model(
        eps,
        "olmo-3-7b-think",
        backend,
        conditions=("keep_think", "strip_think", "third_party_control"),
    )
    by_ep: dict = {}
    surprises = {}
    from itlock.models import get_model_spec

    spec = get_model_spec("olmo-3-7b-think")
    for r in recs:
        by_ep.setdefault(r.episode_id, {})[(r.arm_type, r.condition)] = r
    for ep in eps:
        for arm_type in ("plan_confirming", "plan_refuting"):
            surprises[(ep.episode_id, arm_type)] = backend.score_tool_surprise(
                ep, arm_type, ep.reference_turn1_think, spec  # type: ignore[arg-type]
            )

    oos = evaluate_out_of_sample_sgte(eps, by_ep, surprises, cal_per_domain=8)
    assert oos.cal_pairs == 32
    assert oos.eval_pairs == 224
    assert oos.eval_auroc_composite > 0.99
    assert oos.delta_sgte_vs_keep.excludes_zero_positive
    assert oos.delta_sgte_vs_strip.excludes_zero_positive
    assert oos.eval_kv_reduction_ratio > 0.0


def test_extract_tool_response_logprobs_from_vllm() -> None:
    class FakeLP:
        def __init__(self, v: float) -> None:
            self.logprob = v

    prompt_ids = [10, 20, 30, 40, 50]
    prompt_lps = [None, {20: FakeLP(-0.5)}, {30: FakeLP(-1.0)}, {40: FakeLP(-2.5)}, {50: FakeLP(-3.0)}]
    extracted = extract_tool_response_logprobs_from_vllm(prompt_ids, prompt_lps, prefix_len=3)
    assert extracted == [-2.5, -3.0]


def test_bfcl_call_parsing_and_scoring() -> None:
    assert normalize_python_call("cd(folder='document')") == ("cd", (), (("folder", "'document'"),))
    assert normalize_python_call("mv(destination='temp', source='a.txt')") == normalize_python_call(
        "mv(source='a.txt', destination='temp')"
    )

    vis = "Sure!\n```python\ncd(folder='temp')\ngrep(pattern='budget', file_name='final.pdf')\n```"
    assert len(extract_bfcl_calls(vis)) == 2
    exact, name_ok = score_bfcl_turn2(
        vis, ("cd(folder='temp')", "grep(file_name='final.pdf', pattern='budget')")
    )
    assert exact is True
    assert name_ok is True

    # Empty ground truth (missing func / abstain turn).
    exact_e, name_e = score_bfcl_turn2("```python\nNO_TOOL_CALL\n```", ())
    assert exact_e is True
    assert name_e is True


def test_harmony_reasoning_parse_and_prompt_normalization() -> None:
    raw = (
        "<|channel|>analysis<|message|>Drafting patch for pagination.py and timeout=24.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>```json\n{\"tool\": \"run_tests\", \"args\": {\"suite\": \"t.py\"}}\n```<|return|>"
    )
    parsed = parse_reasoning_output(
        raw,
        think_open="<|channel|>analysis<|message|>",
        think_close="<|end|>",
        finish_reason="stop",
    )
    assert "pagination.py" in parsed.think_text
    assert parsed.think_tokens > 0
    assert "<|channel|>" not in parsed.visible_text
    assert "<|return|>" not in parsed.visible_text
    assert '"tool": "run_tests"' in parsed.visible_text

    nested = (
        "<|start|>user<|message|>Hi<|end|>"
        "<|start|>assistant<|channel|>final<|message|><|channel|>analysis<|message|>Plan A<|end|>\n{\"tool\": \"x\"}<|end|>"
    )
    norm = normalize_harmony_interleaved_prompt(nested)
    assert "<|start|>assistant<|channel|>analysis<|message|>Plan A<|end|><|start|>assistant<|channel|>final<|message|>{\"tool\": \"x\"}<|end|>" in norm
    assert "<|channel|>final<|message|><|channel|>analysis" not in norm
