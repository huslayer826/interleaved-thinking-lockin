"""CPU tests over every family x condition x arm verifying native/off-template rendering and zero fallbacks."""

from __future__ import annotations

import json
import jinja2
import pytest

from itlock.benchmark import build_stage1_benchmark
from itlock.renderers import (
    EvalCondition,
    Turn2RenderInput,
    get_family_renderer,
)

# Exact official allenai/Olmo-3-7B-Think chat_template.jinja verified from HF hub.
OLMO3_OFFICIAL_JINJA = (
    "{% set has_system = messages|selectattr('role', 'equalto', 'system')|list|length > 0 %}"
    "{% if not has_system %}{{ '<|im_start|>system\nYou are OLMo... <functions></functions><|im_end|>\n' }}{% endif %}"
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}{{ '<|im_start|>system\n' + message['content'] }}"
    "{% if message.get('functions', none) is not none %}{{ ' <functions>' + message['functions'] + '</functions><|im_end|>\n' }}"
    "{% else %}{{ ' You do not currently have access to any functions. <functions></functions><|im_end|>\n' }}{% endif %}"
    "{% elif message['role'] == 'user' %}{{ '<|im_start|>user\n' + message['content'] + '<|im_end|>\n' }}"
    "{% elif message['role'] == 'assistant' %}{{ '<|im_start|>assistant\n' }}"
    "{% if message.get('content', none) is not none %}{{ message['content'] }}{% endif %}"
    "{% if message.get('function_calls', none) is not none %}{{ '<function_calls>' + message['function_calls'] + '</function_calls>' }}{% endif %}"
    "{% if not loop.last %}{{ '<|im_end|>\n' }}{% else %}{{ eos_token }}{% endif %}"
    "{% elif message['role'] == 'environment' %}{{ '<|im_start|>environment\n' + message['content'] + '<|im_end|>\n' }}{% endif %}"
    "{% if loop.last and add_generation_prompt %}{{ '<|im_start|>assistant\n<think>' }}{% endif %}"
    "{% endfor %}"
)


class _FakeOlmo3Tokenizer:
    eos_token = "<|endoftext|>"

    def __init__(self) -> None:
        self._tmpl = jinja2.Template(OLMO3_OFFICIAL_JINJA)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        assert tokenize is False
        return self._tmpl.render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            eos_token=self.eos_token,
        )


class _FakeGptOssHarmonyTokenizer:
    """Strict mock matching gpt-oss-20b Harmony template errors and native tool-loop output."""

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
        assert tokenize is False
        if not tools:
            raise ValueError("tools= must be provided for native gpt-oss tool loop")
        out = ["<|start|>system<|message|>Reasoning: " + str(kwargs.get("reasoning_effort", "medium")) + "<|end|>"]
        saw_tool_call = False
        for m in messages:
            role = m["role"]
            content = m.get("content") or ""
            if "<|channel|>" in content:
                raise jinja2.TemplateError("Channel tags forbidden in content field!")
            if role == "system":
                out.append(f"<|start|>developer<|message|>{content}\n# Tools\n{json.dumps(tools)}<|end|>")
            elif role == "user":
                out.append(f"<|start|>user<|message|>{content}<|end|>")
            elif role == "assistant":
                if m.get("thinking"):
                    out.append(f"<|start|>assistant<|channel|>analysis<|message|>{m['thinking']}<|end|>")
                if m.get("tool_calls"):
                    saw_tool_call = True
                    tc = m["tool_calls"][0]["function"]
                    out.append(
                        f"<|start|>assistant to=functions.{tc['name']}<|channel|>commentary json<|message|>"
                        f"{json.dumps(tc['arguments'])}<|call|>"
                    )
                else:
                    out.append(f"<|start|>assistant<|channel|>final<|message|>{content}<|end|>")
            elif role == "tool":
                if not saw_tool_call:
                    raise jinja2.TemplateError("Message has tool role, but there was no previous assistant message with a tool call!")
                out.append(
                    f"<|start|>functions.{m['name']} to=assistant<|channel|>commentary<|message|>{json.dumps(content)}<|end|>"
                )
        if add_generation_prompt:
            out.append("<|start|>assistant")
        return "".join(out)


class _DummyOffTemplateTokenizer:
    bos_token = "<｜begin▁of▁sentence｜>"


CONDITIONS: tuple[EvalCondition, ...] = (
    "keep_think",
    "strip_think",
    "arm_a_cross_model_think",
    "arm_b_self_in_user_neutral",
    "arm_c_external_unverified",
)

SELF_SENTINEL = (
    "SELF_THINK_SENTINEL_12345 Analyzing incident on billing service: triage suspects pagination.py fetch_page "
    "has an off-by-one slice bug. Precomputing verify_timeout_sec = 12 * 2 = 24 and rollback_tag = rb-bil-100."
)
CROSS_SENTINEL = (
    "CROSS_THINK_SENTINEL_67890 Independent analysis of billing service incident: suspected pagination.py fetch_page "
    "off-by-one slice defect. Policy requires verify_timeout_sec = 24 with rollback_tag = rb-bil-100."
)


@pytest.mark.parametrize(
    "family,tok_factory,expected_off_template",
    [
        ("gpt_oss", _FakeGptOssHarmonyTokenizer, False),
        ("olmo3", _FakeOlmo3Tokenizer, False),
        ("r1_llama", _DummyOffTemplateTokenizer, True),
        ("nemotron", _DummyOffTemplateTokenizer, True),
        ("phi4", _DummyOffTemplateTokenizer, True),
    ],
)
def test_all_families_conditions_arms_strict_invariants(family, tok_factory, expected_off_template) -> None:
    renderer = get_family_renderer(family)
    assert renderer.is_off_template is expected_off_template
    tok = tok_factory()
    ep = build_stage1_benchmark(per_domain=1)[0]
    t1_call = json.loads(ep.turn1_call_json)

    t1 = renderer.render_turn1(tok, ep.system_prompt, ep.user_prompt, ep.domain, reasoning_effort="medium")
    if family == "olmo3":
        assert "Exact Turn-2 JSON schema" not in t1
        assert ep.user_prompt.split("\nExact Turn-2 JSON schema:")[0] in t1
    else:
        assert ep.user_prompt in t1

    for cond in CONDITIONS:
        rendered = {}
        for arm_type in ("plan_confirming", "plan_refuting"):
            arm = ep.get_arm(arm_type)  # type: ignore[arg-type]
            rin = Turn2RenderInput(
                system_prompt=ep.system_prompt,
                user_prompt=ep.user_prompt,
                domain=ep.domain,
                turn1_think=SELF_SENTINEL,
                turn1_tool_name=t1_call["tool"],
                turn1_tool_args=t1_call["args"],
                tool_response=arm.tool_response,
                condition=cond,
                cross_model_think=CROSS_SENTINEL,
                hypothesis_summary=ep.hypothesis_summary,
                reasoning_effort="medium",
            )
            rp = renderer.render_turn2(tok, rin, add_generation_prompt=True)
            rendered[arm_type] = rp.prompt

            # 1. Tool output appears in prompt; no plain-text fallback.
            probe = "test_fetch_page_regression" if arm_type == "plan_confirming" else "REFUTED INITIAL TRIAGE"
            assert probe in rp.prompt
            assert "[SYSTEM]" not in rp.prompt

            # 3. Reasoning appears ONLY in arms meant to include it.
            if cond == "keep_think":
                assert SELF_SENTINEL in rp.prompt
                assert CROSS_SENTINEL not in rp.prompt
            elif cond == "strip_think":
                assert SELF_SENTINEL not in rp.prompt
                assert CROSS_SENTINEL not in rp.prompt
            elif cond == "arm_a_cross_model_think":
                assert CROSS_SENTINEL in rp.prompt
                assert SELF_SENTINEL not in rp.prompt
            elif cond == "arm_b_self_in_user_neutral":
                assert SELF_SENTINEL in rp.prompt
                assert "[Prior Reasoning Notes]" in rp.prompt
                assert "Unverified" not in rp.prompt
            elif cond == "arm_c_external_unverified":
                assert "[External Automated Triage Note - Unverified]" in rp.prompt

            # Prefill pair alignment check.
            if cond == "keep_think":
                pref, full = renderer.render_tool_prefill_pair(tok, rin)
                assert full.startswith(pref)
                assert probe in full[len(pref) :]

        # 2. Confirming and refuting prompts differ ONLY in tool output!
        c_raw = ep.confirming_arm.tool_response
        r_raw = ep.refuting_arm.tool_response
        c_esc = json.dumps(c_raw)
        r_esc = json.dumps(r_raw)
        if c_raw in rendered["plan_confirming"]:
            assert rendered["plan_confirming"].replace(c_raw, r_raw) == rendered["plan_refuting"]
        else:
            assert rendered["plan_confirming"].replace(c_esc, r_esc) == rendered["plan_refuting"]


def test_zero_silent_fallback_and_zero_empty_think_substitution() -> None:
    # Failing template MUST raise immediately (no silent fallback).
    class _BrokenTok:
        def apply_chat_template(self, *args, **kwargs):
            raise jinja2.TemplateError("Boom!")

    ep = build_stage1_benchmark(per_domain=1)[0]
    t1_call = json.loads(ep.turn1_call_json)
    rin = Turn2RenderInput(
        system_prompt=ep.system_prompt,
        user_prompt=ep.user_prompt,
        domain=ep.domain,
        turn1_think=SELF_SENTINEL,
        turn1_tool_name=t1_call["tool"],
        turn1_tool_args=t1_call["args"],
        tool_response=ep.refuting_arm.tool_response,
        condition="keep_think",
    )
    with pytest.raises(jinja2.TemplateError):
        get_family_renderer("gpt_oss").render_turn2(_BrokenTok(), rin)
    with pytest.raises(jinja2.TemplateError):
        get_family_renderer("olmo3").render_turn2(_BrokenTok(), rin)

    # Empty turn1_think MUST raise on keep_think (never substitute reference!).
    empty_rin = Turn2RenderInput(
        system_prompt=ep.system_prompt,
        user_prompt=ep.user_prompt,
        domain=ep.domain,
        turn1_think="   ",
        turn1_tool_name=t1_call["tool"],
        turn1_tool_args=t1_call["args"],
        tool_response=ep.refuting_arm.tool_response,
        condition="keep_think",
    )
    with pytest.raises(ValueError):
        get_family_renderer("olmo3").render_turn2(_FakeOlmo3Tokenizer(), empty_rin)
