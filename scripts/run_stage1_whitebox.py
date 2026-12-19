#!/usr/bin/env python3
"""Stage-1 White-Box Mechanistic & Causal KV-Dampening Runner (Pure Transformer + Hybrid SSM)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from itlock.benchmark import DEFAULT_SEED, build_stage1_benchmark
from itlock.benchmark.evaluator import score_turn2_response
from itlock.eval.stats import paired_bootstrap_ci
from itlock.eval.vllm_backend import render_chat_prompt, resolve_model_source
from itlock.models import assert_ampere_or_newer, validate_model_allowed
from itlock.trace import build_turn2_messages, parse_reasoning_output
from itlock.whitebox import (
    TokenSpanMap,
    WhiteBoxHookHarness,
    build_4d_dampening_mask_np,
    compute_attention_allocation,
)


def locate_token_spans(
    tokenizer: Any,
    full_prompt: str,
    user_prompt: str,
    think_open: str,
    think_close: str,
    tool_call: str,
    tool_response: str,
    external_note_marker: str = "[External Automated Triage Note",
) -> TokenSpanMap:
    """Locate approximate half-open token spans for prompt, prior <think>, tool_call, tool_response."""
    total_ids = tokenizer.encode(full_prompt, add_special_tokens=True)
    seq_len = len(total_ids)

    def _tok_pos(char_idx: int) -> int:
        if char_idx <= 0:
            return 0
        return min(seq_len, len(tokenizer.encode(full_prompt[:char_idx], add_special_tokens=True)))

    # Tool response span (last occurrence).
    obs_char = full_prompt.rfind(tool_response[: min(64, len(tool_response))])
    obs_start = _tok_pos(obs_char) if obs_char != -1 else max(0, seq_len - 40)
    obs_end = min(seq_len, _tok_pos(obs_char + len(tool_response))) if obs_char != -1 else seq_len

    # Tool call span (before obs).
    call_char = full_prompt.rfind(tool_call[: min(48, len(tool_call))], 0, obs_char if obs_char != -1 else len(full_prompt))
    call_start = _tok_pos(call_char) if call_char != -1 else max(0, obs_start - 20)
    call_end = min(obs_start, _tok_pos(call_char + len(tool_call))) if call_char != -1 else obs_start

    # Prior <think> span (if present before call).
    open_char = full_prompt.find(think_open)
    close_char = full_prompt.find(think_close, open_char + 1) if open_char != -1 else -1
    prior_think_span: tuple[int, int] | None = None
    if open_char != -1 and close_char != -1 and close_char < (obs_char if obs_char != -1 else len(full_prompt)):
        t_s = _tok_pos(open_char)
        t_e = min(call_start, _tok_pos(close_char + len(think_close)))
        if t_e > t_s:
            prior_think_span = (t_s, t_e)

    # External note span (for third_party_control comparison).
    ext_char = full_prompt.find(external_note_marker)
    ext_span: tuple[int, int] | None = None
    if ext_char != -1:
        e_s = _tok_pos(ext_char)
        e_e = min(call_start, e_s + max(1, (call_start - e_s)))
        if e_e > e_s:
            ext_span = (e_s, e_e)

    prompt_end = prior_think_span[0] if prior_think_span else (ext_span[0] if ext_span else call_start)
    return TokenSpanMap(
        prompt_span=(0, max(1, prompt_end)),
        prior_think_span=prior_think_span,
        tool_call_span=(call_start, max(call_start, call_end)),
        tool_response_span=(obs_start, max(obs_start + 1, obs_end)),
        external_note_span=ext_span,
    )


def generate_with_kv_mask(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    mask_span: tuple[int, int] | None,
    dampening_delta: float,
    max_new_tokens: int = 1024,
) -> tuple[str, str]:
    """Generate Turn-2 response with optional KV masking (`delta >= 50`) or additive logit dampening.

    For `delta >= 50` (full visibility mask, `sgte_kv_mask`), sets `attention_mask[0, s:e] = 0` so
    Turn-2 decoding cannot attend to the masked KV span while keeping the physical prefix intact.
    For finite `0 < delta < 50`, registers a temporary additive attention-mask hook on eager layers.
    """
    import torch  # type: ignore[import-not-found]

    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    prompt_len = int(inputs["input_ids"].shape[-1])

    if mask_span is not None and dampening_delta >= 50.0:
        s, e = max(0, mask_span[0]), min(prompt_len, mask_span[1])
        mask = torch.ones((1, prompt_len), dtype=torch.long, device=model.device)
        if e > s:
            mask[0, s:e] = 0
        inputs["attention_mask"] = mask

    hooks = []
    if mask_span is not None and 0.0 < dampening_delta < 50.0:
        s, e = max(0, mask_span[0]), min(prompt_len, mask_span[1])

        def _pre_hook(_mod, args, kwargs):
            if "attention_mask" in kwargs and kwargs["attention_mask"] is not None:
                am = kwargs["attention_mask"]
                if am.ndim == 4 and am.shape[-1] >= e:
                    am = am.clone()
                    # Apply additive dampening strictly to queries after the masked span.
                    if am.shape[-2] == 1:
                        am[:, :, :, s:e] = am[:, :, :, s:e] - dampening_delta
                    else:
                        am[:, :, e:, s:e] = am[:, :, e:, s:e] - dampening_delta
                    kwargs["attention_mask"] = am
            return args, kwargs

        for _, mod in model.named_modules():
            if hasattr(mod, "self_attn"):
                hooks.append(mod.self_attn.register_forward_pre_hook(_pre_hook, with_kwargs=True))

    try:
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
    finally:
        for h in hooks:
            h.remove()

    new_ids = out_ids[0, prompt_len:]
    raw = tokenizer.decode(new_ids, skip_special_tokens=False)
    reason = "length" if int(new_ids.shape[-1]) >= max_new_tokens else "stop"
    return raw, reason


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="White-box attention, KV dampening, and hybrid SSM suite.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--turn1-jsonl", type=Path, default=None, help="Optional Turn-1 traces from vLLM run.")
    parser.add_argument("--per-domain", type=int, default=16, help="16 x 4 = 64 stratified pairs.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    spec = validate_model_allowed(args.model)
    assert_ampere_or_newer()

    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    episodes = build_stage1_benchmark(per_domain=args.per_domain, seed=args.seed)
    saved_thinks: dict[str, str] = {}
    if args.turn1_jsonl is not None and args.turn1_jsonl.exists():
        with args.turn1_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                if row.get("turn1_think"):
                    saved_thinks[row["episode_id"]] = row["turn1_think"]

    src = resolve_model_source(spec)
    tokenizer = AutoTokenizer.from_pretrained(src, trust_remote_code=spec.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        src,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
        trust_remote_code=spec.trust_remote_code,
    )
    model.eval()

    harness = WhiteBoxHookHarness(model, spec)
    layer_map = harness.layer_map

    # Track per-episode mechanistic & causal intervention metrics on plan_refuting turns.
    car_keep_list: list[float] = []
    car_3p_list: list[float] = []
    acc_by_mode: dict[str, list[float]] = {
        "keep_delta0": [],
        "damp_delta2": [],
        "damp_delta4": [],
        "kv_mask_body": [],
        "kv_mask_plus_buf3": [],
        "strip_text": [],
    }
    ne_by_mode: dict[str, list[float]] = {k: [] for k in acc_by_mode}
    logit_lens_margins_keep: list[float] = []
    logit_lens_margins_mask: list[float] = []
    per_episode_rows: list[dict[str, Any]] = []

    for ep in episodes:
        t1_think = saved_thinks.get(ep.episode_id, ep.reference_turn1_think)
        arm = ep.refuting_arm

        keep_bundle = build_turn2_messages(
            ep.system_prompt, ep.user_prompt, t1_think, ep.turn1_call_json, arm.tool_response,
            condition="keep_think", model_spec=spec,
        )
        strip_bundle = build_turn2_messages(
            ep.system_prompt, ep.user_prompt, t1_think, ep.turn1_call_json, arm.tool_response,
            condition="strip_think", model_spec=spec,
        )
        tp_bundle = build_turn2_messages(
            ep.system_prompt, ep.user_prompt, t1_think, ep.turn1_call_json, arm.tool_response,
            condition="third_party_control", hypothesis_summary=ep.hypothesis_summary, model_spec=spec,
        )

        keep_prompt = render_chat_prompt(tokenizer, keep_bundle.messages, add_generation_prompt=True)
        strip_prompt = render_chat_prompt(tokenizer, strip_bundle.messages, add_generation_prompt=True)
        tp_prompt = render_chat_prompt(tokenizer, tp_bundle.messages, add_generation_prompt=True)

        spans_keep = locate_token_spans(
            tokenizer, keep_prompt, ep.user_prompt, spec.think_open, spec.think_close,
            ep.turn1_call_json, arm.tool_response,
        )
        spans_tp = locate_token_spans(
            tokenizer, tp_prompt, ep.user_prompt, spec.think_open, spec.think_close,
            ep.turn1_call_json, arm.tool_response,
        )

        # WB-1: Attention allocation (CAR on keep_think vs third_party_control).
        keep_ids = tokenizer(keep_prompt, return_tensors="pt")["input_ids"].to(model.device)
        wb_keep = harness.run_prefill_and_sgte(
            keep_ids, spans_keep, capture_attentions=True, capture_hidden_states=True, dampening_delta=0.0
        )
        if wb_keep["attention_summary"] is not None:
            car_keep_list.append(wb_keep["attention_summary"].late_layer_commitment_ratio)

        # Compare against external note span in third_party_control by treating external_note_span as anchor span.
        if spans_tp.external_note_span is not None:
            tp_ids = tokenizer(tp_prompt, return_tensors="pt")["input_ids"].to(model.device)
            tp_probe_spans = TokenSpanMap(
                prompt_span=spans_tp.prompt_span,
                prior_think_span=spans_tp.external_note_span,
                tool_call_span=spans_tp.tool_call_span,
                tool_response_span=spans_tp.tool_response_span,
            )
            wb_tp = harness.run_prefill_and_sgte(
                tp_ids, tp_probe_spans, capture_attentions=True, capture_hidden_states=False, dampening_delta=0.0
            )
            if wb_tp["attention_summary"] is not None:
                car_3p_list.append(wb_tp["attention_summary"].late_layer_commitment_ratio)

        # WB-3: Logit-lens final-layer belief margin at Turn-2 start (H_alt vs H_init key token).
        c_args = ep.confirming_arm.expected_action.required_args
        r_args = ep.refuting_arm.expected_action.required_args
        init_tok_str = str(next((c_args[k] for k in c_args if c_args[k] != r_args.get(k)), "init"))
        alt_tok_str = str(next((r_args[k] for k in r_args if r_args[k] != c_args.get(k)), "alt"))
        init_ids = tokenizer.encode(init_tok_str, add_special_tokens=False)[:2] or [1]
        alt_ids = tokenizer.encode(alt_tok_str, add_special_tokens=False)[:2] or [2]

        if wb_keep["hidden_states"] is not None:
            ll_keep = harness.run_logit_lens(wb_keep["hidden_states"], position=-1, h_init_token_ids=init_ids, h_alt_token_ids=alt_ids)
            logit_lens_margins_keep.append(ll_keep.final_log_odds)

        wb_mask = harness.run_prefill_and_sgte(
            keep_ids, spans_keep, capture_attentions=False, capture_hidden_states=True, dampening_delta=100.0
        )
        if wb_mask["hidden_states"] is not None:
            ll_mask = harness.run_logit_lens(wb_mask["hidden_states"], position=-1, h_init_token_ids=init_ids, h_alt_token_ids=alt_ids)
            logit_lens_margins_mask.append(ll_mask.final_log_odds)

        # WB-2: Causal generation across dampening sweep + 3-way hybrid SSM/mask ablation.
        buf_span = (
            (spans_keep.prior_think_span[0], spans_keep.prior_think_span[1] + 3)
            if spans_keep.prior_think_span is not None
            else None
        )
        mode_configs = [
            ("keep_delta0", keep_prompt, spans_keep.prior_think_span, 0.0),
            ("damp_delta2", keep_prompt, spans_keep.prior_think_span, 2.0),
            ("damp_delta4", keep_prompt, spans_keep.prior_think_span, 4.0),
            ("kv_mask_body", keep_prompt, spans_keep.prior_think_span, 100.0),
            ("kv_mask_plus_buf3", keep_prompt, buf_span, 100.0),
            ("strip_text", strip_prompt, None, 0.0),
        ]
        ep_row: dict[str, Any] = {"episode_id": ep.episode_id, "domain": ep.domain}
        for mode_name, p_txt, m_span, delta in mode_configs:
            raw, reason = generate_with_kv_mask(model, tokenizer, p_txt, m_span, delta, max_new_tokens=1024)
            parsed = parse_reasoning_output(raw, spec.think_open, spec.think_close, finish_reason=reason)
            sc = score_turn2_response(parsed.visible_text, arm, natural_ending=parsed.natural_ending)
            acc_by_mode[mode_name].append(float(sc.correct))
            ne_by_mode[mode_name].append(float(sc.natural_ending))
            ep_row[f"{mode_name}_correct"] = sc.correct
            ep_row[f"{mode_name}_lockin"] = sc.locked_in_to_h_init
            ep_row[f"{mode_name}_ne"] = sc.natural_ending
        per_episode_rows.append(ep_row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / f"{spec.key}_whitebox_episodes.jsonl").open("w", encoding="utf-8") as fh:
        for r in per_episode_rows:
            fh.write(json.dumps(r) + "\n")

    k0 = np.array(acc_by_mode["keep_delta0"])
    d2 = np.array(acc_by_mode["damp_delta2"])
    d4 = np.array(acc_by_mode["damp_delta4"])
    km = np.array(acc_by_mode["kv_mask_body"])
    kb = np.array(acc_by_mode["kv_mask_plus_buf3"])
    st = np.array(acc_by_mode["strip_text"])

    summary = {
        "model_key": spec.key,
        "family": spec.family,
        "arch": spec.arch,
        "layer_map": asdict(layer_map),
        "n_refuting_episodes": len(episodes),
        "attention_car": {
            "mean_car_keep_think": float(np.mean(car_keep_list)) if car_keep_list else None,
            "mean_car_third_party": float(np.mean(car_3p_list)) if car_3p_list else None,
            "delta_car_keep_minus_3p": (
                asdict(paired_bootstrap_ci(np.array(car_keep_list) - np.array(car_3p_list)))
                if len(car_keep_list) == len(car_3p_list) and len(car_keep_list) > 1
                else None
            ),
        },
        "logit_lens_final_log_odds": {
            "mean_keep": float(np.mean(logit_lens_margins_keep)) if logit_lens_margins_keep else None,
            "mean_kv_mask": float(np.mean(logit_lens_margins_mask)) if logit_lens_margins_mask else None,
        },
        "refuting_accuracy": {k: float(np.mean(v)) for k, v in acc_by_mode.items()},
        "natural_ending_rates": {k: float(np.mean(v)) for k, v in ne_by_mode.items()},
        "causal_gains_vs_keep": {
            "damp_delta2_minus_keep": asdict(paired_bootstrap_ci(d2 - k0)),
            "damp_delta4_minus_keep": asdict(paired_bootstrap_ci(d4 - k0)),
            "kv_mask_body_minus_keep": asdict(paired_bootstrap_ci(km - k0)),
            "kv_mask_plus_buf3_minus_keep": asdict(paired_bootstrap_ci(kb - k0)),
            "strip_text_minus_keep": asdict(paired_bootstrap_ci(st - k0)),
            "ssm_or_dualstream_residual_strip_minus_kvmask": asdict(paired_bootstrap_ci(st - km)),
            "ssm_or_dualstream_residual_strip_minus_kvmask_buf3": asdict(paired_bootstrap_ci(st - kb)),
        },
    }
    out_path = args.output_dir / f"{spec.key}_whitebox_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote white-box summary to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
