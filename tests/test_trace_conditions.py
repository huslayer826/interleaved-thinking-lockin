"""Tests for <think> parsing, natural-ending telemetry, counterfactual conditions, and budget forcing."""

from itlock.models import get_model_spec
from itlock.trace import (
    approximate_token_count,
    build_budget_forcing_plan,
    build_turn2_messages,
    parse_reasoning_output,
)


def test_parse_explicit_and_implicit_think_and_natural_ending() -> None:
    p1 = parse_reasoning_output(
        "<think>\nStep 1: check tests.\n</think>\n```json\n{\"tool\": \"run_tests\", \"args\": {}}\n```",
        finish_reason="stop",
    )
    assert p1.think_text == "Step 1: check tests."
    assert "run_tests" in p1.visible_text
    assert p1.natural_ending is True
    assert p1.truncated is False

    # Implicit-open chat template (only </think> appears in completion).
    p2 = parse_reasoning_output("Inspecting schema.\n</think>\nDone.", finish_reason="stop")
    assert p2.think_text == "Inspecting schema."
    assert p2.visible_text == "Done."

    # Truncated due to max_tokens.
    p3 = parse_reasoning_output("<think>\nStill reasoning forever...", finish_reason="length")
    assert p3.natural_ending is False
    assert p3.truncated is True
    assert p3.visible_text == ""


def test_turn2_conditions_preserve_invariant_and_length_match_third_party() -> None:
    sys_p = "System prompt."
    usr_p = "User task description."
    t1_think = " ".join([f"reasoning_step_{i}" for i in range(60)])
    t1_call = '{"tool": "run_tests", "args": {"suite": "tests/test_a.py"}}'
    tool_obs = '{"status": "REFUTED"}'

    keep = build_turn2_messages(sys_p, usr_p, t1_think, t1_call, tool_obs, "keep_think")
    strip = build_turn2_messages(sys_p, usr_p, t1_think, t1_call, tool_obs, "strip_think")
    third = build_turn2_messages(
        sys_p,
        usr_p,
        t1_think,
        t1_call,
        tool_obs,
        "third_party_control",
        hypothesis_summary="Suspected pagination off-by-one.",
    )

    # Tool call and tool response are preserved verbatim in all three.
    assert t1_call in keep.messages[2]["content"]
    assert strip.messages[2]["content"] == t1_call
    assert third.messages[2]["content"] == t1_call
    assert keep.messages[3]["content"] == strip.messages[3]["content"] == third.messages[3]["content"] == tool_obs

    # keep preserves <think>, strip removes it, third_party replaces with exact-length external note.
    assert "<think>" in keep.messages[2]["content"]
    assert "<think>" not in strip.messages[2]["content"]
    assert "<think>" not in third.messages[2]["content"]
    assert "[External Automated Triage Note" in third.messages[1]["content"]
    assert abs(third.external_note_tokens - approximate_token_count(t1_think)) <= 1


def test_budget_forcing_plan_native_vs_wait() -> None:
    olmo = get_model_spec("olmo-3-7b-think")
    oss = get_model_spec("gpt-oss-20b")

    p_olmo = build_budget_forcing_plan("extended", olmo)
    assert p_olmo["mode"] == "budget_forcing"
    assert p_olmo["continuation_cue"] == "\nWait"

    p_oss = build_budget_forcing_plan("extended", oss)
    assert p_oss["mode"] == "native_effort"
    assert p_oss["reasoning_effort"] == "high"
