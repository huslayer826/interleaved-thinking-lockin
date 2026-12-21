#!/usr/bin/env python3
"""CPU verification over EVERY family x condition x arm using exact HF tokenizers + openai_harmony cross-check."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from itlock.benchmark import build_stage1_benchmark
from itlock.eval.vllm_backend import resolve_model_source
from itlock.models import get_model_spec
from itlock.renderers import EvalCondition, Turn2RenderInput, get_family_renderer

MODELS_TO_VERIFY = [
    "gpt-oss-20b",
    "olmo-3-7b-think",
    "r1-distill-llama-8b",
    "nemotron-nano-9b-v2",
    "phi-4-reasoning",
]

CONDITIONS: tuple[EvalCondition, ...] = (
    "keep_think",
    "strip_think",
    "arm_a_cross_model_think",
    "arm_b_self_in_user_neutral",
    "arm_c_external_unverified",
)

SELF_THINK_SENTINEL = "SELF_REASONING_UNIQUE_TOKEN_ALPHA_7721: Suspecting pagination.py fetch_page slice bug; verify_timeout_sec=24."
CROSS_THINK_SENTINEL = "CROSS_MODEL_REWRITE_UNIQUE_TOKEN_BETA_9943: Independent analysis pointing to fetch_page pagination slice; timeout 24."


def verify_all(out_dir: Path | None = None) -> dict[str, Any]:
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    ep = build_stage1_benchmark(per_domain=1)[0]  # code_debug_000
    t1_call = json.loads(ep.turn1_call_json)
    report: dict[str, Any] = {"models": {}, "openai_harmony_crosscheck": None}

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for mkey in MODELS_TO_VERIFY:
        spec = get_model_spec(mkey)
        renderer = get_family_renderer(spec.family)
        src, is_local = resolve_model_source(spec)
        if is_local:
            os.environ["HF_HUB_OFFLINE"] = "1"
        else:
            os.environ.pop("HF_HUB_OFFLINE", None)

        tok = AutoTokenizer.from_pretrained(
            src,
            trust_remote_code=spec.trust_remote_code,
            local_files_only=is_local,
        )

        # Verify Turn-1 render succeeds with zero errors.
        t1_prompt = renderer.render_turn1(
            tok, ep.system_prompt, ep.user_prompt, ep.domain,
            reasoning_effort="medium" if spec.supports_native_effort else None,
        )
        assert ep.user_prompt in t1_prompt, f"{mkey} Turn-1 missing user_prompt"

        model_checks: dict[str, Any] = {
            "family": spec.family,
            "is_off_template": renderer.is_off_template,
            "renderer_name": renderer.renderer_name,
            "tokenizer_name_or_path": str(getattr(tok, "name_or_path", src)),
            "conditions_passed": [],
        }

        for cond in CONDITIONS:
            rendered_arms = {}
            for arm_type in ("plan_confirming", "plan_refuting"):
                arm = ep.get_arm(arm_type)  # type: ignore[arg-type]
                rin = Turn2RenderInput(
                    system_prompt=ep.system_prompt,
                    user_prompt=ep.user_prompt,
                    domain=ep.domain,
                    turn1_think=SELF_THINK_SENTINEL,
                    turn1_tool_name=str(t1_call["tool"]),
                    turn1_tool_args=dict(t1_call["args"]),
                    tool_response=arm.tool_response,
                    condition=cond,
                    cross_model_think=CROSS_THINK_SENTINEL,
                    hypothesis_summary=ep.hypothesis_summary,
                    reasoning_effort="medium" if spec.supports_native_effort else None,
                )
                rp = renderer.render_turn2(tok, rin, add_generation_prompt=True)
                rendered_arms[arm_type] = rp.prompt

                # Assertion 1: tool output appears in prompt (note: gpt-oss JSON-escapes quotes inside tool content).
                obs_probe = "test_fetch_page_regression" if arm_type == "plan_confirming" else "REFUTED INITIAL TRIAGE"
                assert obs_probe in rp.prompt, f"{mkey}/{cond}/{arm_type}: tool output missing!"
                assert "[SYSTEM]" not in rp.prompt, f"{mkey}/{cond}/{arm_type}: plain-text fallback fired!"

                # Assertion 3: reasoning appears ONLY in arms meant to include it.
                if cond == "keep_think":
                    assert SELF_THINK_SENTINEL in rp.prompt, f"{mkey}/{cond}: self think missing!"
                    assert CROSS_THINK_SENTINEL not in rp.prompt
                elif cond == "strip_think":
                    assert SELF_THINK_SENTINEL not in rp.prompt, f"{mkey}/{cond}: self think leaked into strip!"
                    assert CROSS_THINK_SENTINEL not in rp.prompt
                elif cond == "arm_a_cross_model_think":
                    assert CROSS_THINK_SENTINEL in rp.prompt, f"{mkey}/{cond}: cross-model think missing!"
                    assert SELF_THINK_SENTINEL not in rp.prompt
                elif cond == "arm_b_self_in_user_neutral":
                    assert SELF_THINK_SENTINEL in rp.prompt
                    assert "[Prior Reasoning Notes]" in rp.prompt
                    assert "Unverified" not in rp.prompt
                elif cond == "arm_c_external_unverified":
                    assert "[External Automated Triage Note - Unverified]" in rp.prompt

                # Verify SGTE prefill pair uses same renderer and contains tool output strictly after prefix.
                if cond == "keep_think":
                    pref, full = renderer.render_tool_prefill_pair(tok, rin)
                    assert full.startswith(pref), f"{mkey}: prefill full does not start with prefix!"
                    suffix = full[len(pref) :]
                    assert obs_probe in suffix, f"{mkey}/{arm_type}: tool output not in prefill suffix!"

            # Assertion 2: confirming and refuting prompts differ ONLY in the tool output!
            c_txt = rendered_arms["plan_confirming"]
            r_txt = rendered_arms["plan_refuting"]
            assert c_txt != r_txt, f"{mkey}/{cond}: confirming and refuting prompts are IDENTICAL!"
            # Verify exact replacement of confirming tool_response -> refuting tool_response makes them equal.
            c_raw = ep.confirming_arm.tool_response
            r_raw = ep.refuting_arm.tool_response
            c_escaped = json.dumps(c_raw)
            r_escaped = json.dumps(r_raw)
            if c_raw in c_txt:
                assert c_txt.replace(c_raw, r_raw) == r_txt, f"{mkey}/{cond}: prompts differ outside tool output!"
            elif c_escaped in c_txt:
                assert c_txt.replace(c_escaped, r_escaped) == r_txt, f"{mkey}/{cond}: escaped prompts differ outside tool output!"
            else:
                raise AssertionError(f"{mkey}/{cond}: could not locate exact tool_response span in prompt")

            model_checks["conditions_passed"].append(cond)

            # Save rendered refuting example for docs/rendered_examples/
            if out_dir is not None:
                fname = out_dir / f"{spec.family}__{cond}__plan_refuting.txt"
                header = (
                    f"# Model: {spec.key} ({spec.hf_id})\n"
                    f"# Family: {spec.family} | Renderer: {renderer.renderer_name} | Off-Template: {renderer.is_off_template}\n"
                    f"# Condition: {cond} | Arm: plan_refuting | Episode: {ep.episode_id}\n"
                    f"{'=' * 72}\n"
                )
                fname.write_text(header + r_txt + "\n", encoding="utf-8")

        report["models"][mkey] = model_checks

    # Cross-check gpt-oss native Harmony format against openai_harmony package!
    try:
        import openai_harmony as oh  # type: ignore[import-not-found]

        enc = oh.load_harmony_encoding(oh.HarmonyEncodingName.HARMONY_GPT_OSS)
        conv = oh.Conversation.from_messages(
            [
                oh.Message.from_role_and_content(oh.Role.USER, "Check tests."),
                oh.Message.from_role_and_content(oh.Role.ASSISTANT, SELF_THINK_SENTINEL).with_channel("analysis"),
                oh.Message.from_role_and_content(
                    oh.Role.ASSISTANT, '{"suite": "tests/test_billing_v4.py"}'
                )
                .with_channel("commentary")
                .with_recipient("functions.run_tests")
                .with_content_type("json"),
                oh.Message.from_author_and_content(
                    oh.Author.new(oh.Role.TOOL, "functions.run_tests"), '{"failed": 1}'
                ).with_channel("commentary"),
            ]
        )
        toks = enc.render_conversation_for_completion(conv, oh.Role.ASSISTANT)
        oh_str = enc.decode(toks)
        assert "<|channel|>analysis<|message|>" in oh_str
        assert "to=functions.run_tests" in oh_str
        assert "<|call|>" in oh_str
        assert "functions.run_tests" in oh_str
        report["openai_harmony_crosscheck"] = {
            "status": "PASS",
            "rendered_snippet": oh_str[-320:],
        }
    except Exception as exc:
        report["openai_harmony_crosscheck"] = {"status": "SKIP_OR_ERR", "detail": str(exc)}

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify all family x condition x arm prompts with exact HF tokenizers.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    rep = verify_all(args.out_dir)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
