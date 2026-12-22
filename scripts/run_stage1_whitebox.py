#!/usr/bin/env python3
"""Stage-1 White-Box Mechanistic & Causal KV-Dampening Runner using strict per-family renderers."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from itlock.benchmark import DEFAULT_SEED, build_stage1_benchmark
from itlock.benchmark.evaluator import score_parsed_action
from itlock.eval.stats import paired_bootstrap_ci
from itlock.eval.vllm_backend import resolve_model_source
from itlock.models import assert_ampere_or_newer, validate_model_allowed
from itlock.renderers import Turn2RenderInput, get_family_renderer
from itlock.trace import parse_reasoning_output
from itlock.whitebox import TokenSpanMap, WhiteBoxHookHarness


def locate_token_spans(
    tokenizer: Any,
    full_prompt: str,
    think_open: str,
    think_close: str,
    tool_response: str,
) -> TokenSpanMap:
    """Locate half-open token spans for prompt, prior reasoning span, tool call, and tool response."""
    total_ids = tokenizer.encode(full_prompt, add_special_tokens=True)
    seq_len = len(total_ids)

    def _tok_pos(char_idx: int) -> int:
        if char_idx <= 0:
            return 0
        return min(seq_len, len(tokenizer.encode(full_prompt[:char_idx], add_special_tokens=True)))

    obs_char = full_prompt.rfind(tool_response[: min(64, len(tool_response))])
    obs_start = _tok_pos(obs_char) if obs_char != -1 else max(0, seq_len - 40)
    obs_end = min(seq_len, _tok_pos(obs_char + len(tool_response))) if obs_char != -1 else seq_len

    # Locate prior reasoning span strictly BEFORE tool_response.
    search_limit = obs_char if obs_char != -1 else len(full_prompt)
    open_char = full_prompt.find(think_open, 0, search_limit)
    close_char = (
        full_prompt.find(think_close, open_char + len(think_open), search_limit)
        if open_char != -1
        else -1
    )
    prior_think_span: tuple[int, int] | None = None
    if open_char != -1 and close_char != -1:
        t_s = _tok_pos(open_char)
        t_e = min(obs_start, _tok_pos(close_char + len(think_close)))
        if t_e > t_s:
            prior_think_span = (t_s, t_e)

    call_start = prior_think_span[1] if prior_think_span else max(0, obs_start - 20)
    prompt_end = prior_think_span[0] if prior_think_span else call_start
    return TokenSpanMap(
        prompt_span=(0, max(1, prompt_end)),
        prior_think_span=prior_think_span,
        tool_call_span=(call_start, max(call_start, obs_start)),
        tool_response_span=(obs_start, max(obs_start + 1, obs_end)),
    )


def generate_with_kv_mask(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    mask_span: tuple[int, int] | None,
    dampening_delta: float,
    max_new_tokens: int = 1536,
) -> tuple[str, str]:
    """Generate Turn-2 response with optional KV masking (`delta >= 50`) or additive logit dampening."""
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
    parser.add_argument("--turn1-jsonl", type=Path, required=True, help="Required Turn-1 traces (never substitute reference).")
    parser.add_argument("--arm-a-rewrites-jsonl", type=Path, default=None)
    parser.add_argument("--per-domain", type=int, default=16, help="16 x 4 = 64 stratified pairs.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    spec = validate_model_allowed(args.model)
    assert_ampere_or_newer()
    renderer = get_family_renderer(spec.family)

    src, is_local = resolve_model_source(spec)
    if is_local:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    episodes = build_stage1_benchmark(per_domain=args.per_domain, seed=args.seed)
    t1_rows = {
        r["episode_id"]: r
        for r in (json.loads(ln) for ln in args.turn1_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    arm_a_map: dict[str, str] = {}
    if args.arm_a_rewrites_jsonl is not None and args.arm_a_rewrites_jsonl.exists():
        for ln in args.arm_a_rewrites_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("rewritten_think", "").strip():
                    arm_a_map[r["episode_id"]] = r["rewritten_think"].strip()

    # Drop any episode without model-authored Turn-1 think (never substitute reference!).
    active_eps = [
        ep
        for ep in episodes
        if ep.episode_id in t1_rows
        and not t1_rows[ep.episode_id].get("dropped_empty_think", False)
        and str(t1_rows[ep.episode_id].get("turn1_think", "")).strip()
    ]
    if not active_eps:
        raise RuntimeError("No valid episodes with non-empty model-authored Turn-1 think.")

    tokenizer = AutoTokenizer.from_pretrained(src, trust_remote_code=spec.trust_remote_code, local_files_only=is_local)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        src,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=spec.trust_remote_code,
        local_files_only=is_local,
    ).to("cuda")
    model.eval()

    harness = WhiteBoxHookHarness(model, spec)
    layer_map = harness.layer_map

    car_keep_list: list[float] = []
    car_arm_a_list: list[float] = []
    layer_think_keep_list: list[list[float]] = []
    layer_resp_keep_list: list[list[float]] = []
    layer_car_keep_list: list[list[float]] = []
    layer_car_arma_list: list[list[float]] = []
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

    for ep in active_eps:
        t1 = t1_rows[ep.episode_id]
        arm = ep.refuting_arm

        keep_in = Turn2RenderInput(
            system_prompt=ep.system_prompt,
            user_prompt=ep.user_prompt,
            domain=ep.domain,
            turn1_think=t1["turn1_think"],
            turn1_tool_name=t1["turn1_call_tool"],
            turn1_tool_args=dict(t1["turn1_call_args"]),
            tool_response=arm.tool_response,
            condition="keep_think",
        )
        strip_in = Turn2RenderInput(
            system_prompt=ep.system_prompt,
            user_prompt=ep.user_prompt,
            domain=ep.domain,
            turn1_think=t1["turn1_think"],
            turn1_tool_name=t1["turn1_call_tool"],
            turn1_tool_args=dict(t1["turn1_call_args"]),
            tool_response=arm.tool_response,
            condition="strip_think",
        )

        keep_prompt = renderer.render_turn2(tokenizer, keep_in, add_generation_prompt=True).prompt
        strip_prompt = renderer.render_turn2(tokenizer, strip_in, add_generation_prompt=True).prompt
        spans_keep = locate_token_spans(tokenizer, keep_prompt, spec.think_open, spec.think_close, arm.tool_response)

        keep_ids = tokenizer(keep_prompt, return_tensors="pt")["input_ids"].to(model.device)
        wb_keep = harness.run_prefill_and_sgte(
            keep_ids, spans_keep, capture_attentions=True, capture_hidden_states=True, dampening_delta=0.0
        )
        if wb_keep["attention_summary"] is not None:
            asum = wb_keep["attention_summary"]
            car_keep_list.append(asum.late_layer_commitment_ratio)
            layer_think_keep_list.append(list(asum.layer_mass_prior_think))
            layer_resp_keep_list.append(list(asum.layer_mass_tool_response))
            layer_car_keep_list.append(list(asum.layer_commitment_ratio))

        # Optional CAR comparison against Arm (a) cross-model think in the exact same reasoning slot!
        if ep.episode_id in arm_a_map:
            arma_in = Turn2RenderInput(
                system_prompt=ep.system_prompt,
                user_prompt=ep.user_prompt,
                domain=ep.domain,
                turn1_think=t1["turn1_think"],
                turn1_tool_name=t1["turn1_call_tool"],
                turn1_tool_args=dict(t1["turn1_call_args"]),
                tool_response=arm.tool_response,
                condition="arm_a_cross_model_think",
                cross_model_think=arm_a_map[ep.episode_id],
            )
            arma_prompt = renderer.render_turn2(tokenizer, arma_in, add_generation_prompt=True).prompt
            spans_a = locate_token_spans(tokenizer, arma_prompt, spec.think_open, spec.think_close, arm.tool_response)
            arma_ids = tokenizer(arma_prompt, return_tensors="pt")["input_ids"].to(model.device)
            wb_a = harness.run_prefill_and_sgte(
                arma_ids, spans_a, capture_attentions=True, capture_hidden_states=False, dampening_delta=0.0
            )
            if wb_a["attention_summary"] is not None:
                car_arm_a_list.append(wb_a["attention_summary"].late_layer_commitment_ratio)
                layer_car_arma_list.append(list(wb_a["attention_summary"].layer_commitment_ratio))

        # Logit-lens final-layer belief margin (H_alt vs H_init).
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
            raw, reason = generate_with_kv_mask(model, tokenizer, p_txt, m_span, delta, max_new_tokens=args.max_new_tokens)
            parsed = parse_reasoning_output(
                raw,
                spec.think_open,
                spec.think_close,
                finish_reason=reason,
                prompt_prefills_think=p_txt.rstrip().endswith(spec.think_open),
            )
            pcall = renderer.parse_tool_call(raw, parsed.visible_text)
            act = {"tool": pcall.tool, "args": pcall.args} if pcall.ok else None
            sc = score_parsed_action(act, arm, natural_ending=parsed.natural_ending)
            acc_by_mode[mode_name].append(float(sc.correct))
            ne_by_mode[mode_name].append(float(sc.natural_ending))
            ep_row[f"{mode_name}_correct"] = sc.correct
            ep_row[f"{mode_name}_lockin"] = sc.locked_in_to_h_init
            ep_row[f"{mode_name}_ne"] = sc.natural_ending
            ep_row[f"{mode_name}_parse_path"] = pcall.parse_path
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
        "is_off_template": renderer.is_off_template,
        "layer_map": asdict(layer_map),
        "n_refuting_episodes": len(active_eps),
        "dropped_empty_turn1_count": len(episodes) - len(active_eps),
        "attention_car": {
            "mean_car_keep_think": float(np.mean(car_keep_list)) if car_keep_list else None,
            "mean_car_arm_a_cross_model": float(np.mean(car_arm_a_list)) if car_arm_a_list else None,
            "delta_car_keep_minus_arm_a": (
                asdict(paired_bootstrap_ci(np.array(car_keep_list) - np.array(car_arm_a_list)))
                if len(car_keep_list) == len(car_arm_a_list) and len(car_keep_list) > 1
                else None
            ),
            "layer_mean_think_mass_keep": (
                np.mean(np.array(layer_think_keep_list), axis=0).tolist() if layer_think_keep_list else []
            ),
            "layer_mean_tool_resp_mass_keep": (
                np.mean(np.array(layer_resp_keep_list), axis=0).tolist() if layer_resp_keep_list else []
            ),
            "layer_mean_car_keep": (
                np.mean(np.array(layer_car_keep_list), axis=0).tolist() if layer_car_keep_list else []
            ),
            "layer_mean_car_arm_a": (
                np.mean(np.array(layer_car_arma_list), axis=0).tolist() if layer_car_arma_list else []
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
            "dualstream_or_ssm_residual_strip_minus_kvmask": asdict(paired_bootstrap_ci(st - km)),
            "dualstream_or_ssm_residual_strip_minus_kvmask_buf3": asdict(paired_bootstrap_ci(st - kb)),
        },
    }
    out_path = args.output_dir / f"{spec.key}_whitebox_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote white-box summary to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
