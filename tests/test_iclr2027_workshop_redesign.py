"""Offline CPU tests for ICLR 2027 Workshop redesign: OLMo-3 schema fix, implicit-open parse fix,
Contrastive Surprise (CS-GTE), 5-turn stateful horizon benchmark, and multi-turn renderers."""

from __future__ import annotations

import json
import numpy as np
import pytest

from itlock.benchmark.evaluator import score_parsed_action
from itlock.benchmark.multiturn_stateful import (
    build_multiturn_stateful_benchmark,
    multiturn_benchmark_fingerprint,
)
from itlock.benchmark.schema import SYSTEM_PROMPT
from itlock.renderers import HistoryTurn, Turn2RenderInput, get_family_renderer
from itlock.sgte import compute_contrastive_surprise_from_logprobs
from itlock.trace import parse_reasoning_output


class _MockOlmoTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = []
        for m in messages:
            role = m["role"]
            content = m.get("content", "")
            fns = m.get("functions")
            fcs = m.get("function_calls")
            if role == "system":
                parts.append(f"<|im_start|>system\n{content}<functions>{fns}</functions><|im_end|>\n")
            elif role == "user":
                parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
            elif role == "assistant":
                fc_str = f"<function_calls>{fcs}</function_calls>" if fcs else ""
                parts.append(f"<|im_start|>assistant\n{content}{fc_str}<|im_end|>\n")
            elif role == "environment":
                parts.append(f"<|im_start|>environment\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n")
        return "".join(parts)


class _MockGptOssTokenizer:
    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=True, reasoning_effort=None):
        assert tools is not None and len(tools) >= 2
        parts = [f"<|start|>system<|message|>EFFORT={reasoning_effort} NTOOLS={len(tools)}<|end|>"]
        for m in messages:
            r = m["role"]
            if r == "assistant":
                if "thinking" in m:
                    parts.append(f"<|start|>assistant<|channel|>analysis<|message|>{m['thinking']}<|end|>")
                tc = m["tool_calls"][0]["function"]
                parts.append(
                    f"<|start|>assistant<|channel|>commentary to=functions.{tc['name']}<|message|>{json.dumps(tc['arguments'])}<|call|>"
                )
            elif r == "tool":
                parts.append(f"<|start|>functions.{m['name']} to=assistant<|channel|>commentary<|message|>{m['content']}<|end|>")
            else:
                parts.append(f"<|start|>{r}<|message|>{m['content']}<|end|>")
        if add_generation_prompt:
            parts.append("<|start|>assistant")
        return "".join(parts)


def test_olmo3_strips_conflicting_turn2_json_hint():
    r = get_family_renderer("olmo3")
    tok = _MockOlmoTokenizer()
    user_p = 'Fix bug.\nExact Turn-2 JSON schema:\n`{"tool": "apply_patch", "args": {}}`'
    p1 = r.render_turn1(tok, SYSTEM_PROMPT, user_p, "code_debug")
    assert "Exact Turn-2 JSON schema" not in p1
    assert "<functions>" in p1

    rin = Turn2RenderInput(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_p,
        domain="code_debug",
        turn1_think="my hypothesis",
        turn1_tool_name="run_tests",
        turn1_tool_args={"suite": "t.py"},
        tool_response='{"failed": 1}',
        condition="keep_think",
    )
    p2 = r.render_turn2(tok, rin).prompt
    assert "Exact Turn-2 JSON schema" not in p2
    assert "my hypothesis" in p2


def test_implicit_open_truncation_does_not_leak_into_visible_text():
    raw = "Okay, let's tackle this. The user wants me to rewrite the scratchpad..."
    parsed = parse_reasoning_output(
        raw_text=raw,
        think_open="<think>",
        think_close="</think>",
        finish_reason="length",
        prompt_prefills_think=True,
    )
    assert parsed.visible_text == ""
    assert parsed.think_text == raw
    assert not parsed.natural_ending


def test_contrastive_surprise_cancels_surface_entropy():
    # Suppose confirming has high intrinsic NLL (low logprob = -5.0 under strip) that keep predicts well (-2.0).
    # Refuting has lower intrinsic NLL (-3.0 under strip) that keep mispredicts (-5.5).
    conf_keep_lp = np.array([-2.0] * 16)
    conf_strip_lp = np.array([-5.0] * 16)
    ref_keep_lp = np.array([-5.5] * 16)
    ref_strip_lp = np.array([-3.0] * 16)

    cs_conf = compute_contrastive_surprise_from_logprobs(conf_keep_lp, conf_strip_lp)
    cs_ref = compute_contrastive_surprise_from_logprobs(ref_keep_lp, ref_strip_lp)
    assert cs_conf.mean_nll < 0.0  # Confirmation -> negative contrastive surprise
    assert cs_ref.mean_nll > 0.0   # Contradiction -> positive contrastive surprise
    assert cs_ref.composite_surprise > cs_conf.composite_surprise


def test_multiturn_stateful_benchmark_determinism_and_scoring():
    eps1 = build_multiturn_stateful_benchmark(per_domain=8, seed=202702)
    eps2 = build_multiturn_stateful_benchmark(per_domain=8, seed=202702)
    assert len(eps1) == 32
    assert multiturn_benchmark_fingerprint(eps1) == multiturn_benchmark_fingerprint(eps2)

    for ep in eps1:
        assert len(ep.prefix_steps) == 3
        # Verify confirming and refuting ground-truth actions both score 1.0 cleanly.
        for arm in (ep.confirming_arm, ep.refuting_arm):
            args = dict(arm.expected_action.required_args)
            for k, subs in arm.expected_action.required_substrings.items():
                args[k] = " ".join(subs)
            sc = score_parsed_action({"tool": arm.expected_action.tool, "args": args}, arm, natural_ending=True)
            assert sc.correct, f"{ep.episode_id} {arm.arm_type} failed self-check: {sc}"

        # Verify locked-in action on refuting arm is detected as incorrect & locked_in.
        init_args = dict(ep.confirming_arm.expected_action.required_args)
        for k, subs in ep.confirming_arm.expected_action.required_substrings.items():
            init_args[k] = " ".join(subs)
        sc_lock = score_parsed_action(
            {"tool": ep.confirming_arm.expected_action.tool, "args": init_args},
            ep.refuting_arm,
            natural_ending=True,
        )
        assert not sc_lock.correct
        assert sc_lock.locked_in_to_h_init


@pytest.mark.parametrize("family", ["gpt_oss", "olmo3", "r1_llama", "nemotron", "phi4"])
def test_multiturn_renderers_all_families(family: str):
    eps = build_multiturn_stateful_benchmark(per_domain=1, seed=202702)
    ep = eps[0]
    renderer = get_family_renderer(family)
    tok = _MockGptOssTokenizer() if family == "gpt_oss" else _MockOlmoTokenizer()

    hist_keep = [
        HistoryTurn(st.tool_name, st.tool_args, st.tool_response, think_text=f"THINK_TURN_{st.turn_index}")
        for st in ep.prefix_steps
    ] + [HistoryTurn(ep.turn4_tool_name, ep.turn4_tool_args, ep.refuting_arm.tool_response, think_text="THINK_TURN_4")]

    hist_strip = [
        HistoryTurn(st.tool_name, st.tool_args, st.tool_response, think_text=None)
        for st in ep.prefix_steps
    ] + [HistoryTurn(ep.turn4_tool_name, ep.turn4_tool_args, ep.refuting_arm.tool_response, think_text=None)]

    p_keep = renderer.render_multiturn(tok, ep.system_prompt, ep.user_prompt, ep.domain, hist_keep, reasoning_effort="medium")
    p_strip = renderer.render_multiturn(tok, ep.system_prompt, ep.user_prompt, ep.domain, hist_strip, reasoning_effort="medium")

    for i in range(1, 5):
        assert f"THINK_TURN_{i}" in p_keep
        assert f"THINK_TURN_{i}" not in p_strip

    pref, full = renderer.render_multiturn_prefill_pair(
        tok, ep.system_prompt, ep.user_prompt, ep.domain, hist_keep, reasoning_effort="medium"
    )
    assert full.startswith(pref)
    assert len(full) > len(pref)
    assert "REFUTED INITIAL HYPOTHESIS" in full[len(pref) :]
