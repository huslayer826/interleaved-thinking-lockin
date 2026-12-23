#!/usr/bin/env python3
"""Pillar-2 5-Turn Stateful Horizon Evaluation Runner.

Runs true 5-turn stateful trajectories across 4 forgetting policies:
  1. `keep_all`     : retain all prior `<think>` blocks across Turns 1-4.
  2. `strip_all`    : evict all prior `<think>` blocks before every turn (tests cumulative amnesia).
  3. `last_1`       : sliding-window forgetting (retain only the immediately preceding turn's `<think>`).
  4. `branch_strip` : retain Turns 1-3 `<think>` until Turn 4, then evict all prior `<think>` right
                      before Turn 5 (the exact causal selective-forgetting counterfactual).

Computes out-of-sample selective forgetting policies routing between `keep_all` and `branch_strip`:
  - `SGTE-Raw` (raw Turn-4 prefill NLL under `keep_all`),
  - `CS-GTE`   (format-invariant Contrastive Surprise: NLL_keep - NLL_strip on Turn-4 output),
  - `Matched-KV Random` (exact analytical expectation at matched eviction rate),
  - `Oracle`   (keep on confirm, branch_strip on refute).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from itlock.benchmark.evaluator import score_parsed_action
from itlock.benchmark.multiturn_stateful import (
    MULTITURN_DEFAULT_PER_DOMAIN,
    MULTITURN_DEFAULT_SEED,
    MultiTurnStatefulEpisode,
    build_multiturn_stateful_benchmark,
    multiturn_benchmark_fingerprint,
)
from itlock.benchmark.schema import ArmType
from itlock.eval.stats import paired_bootstrap_ci
from itlock.eval.vllm_backend import (
    VLLMEngineWrapper,
    compute_auroc,
    extract_tool_response_logprobs_from_vllm,
)
from itlock.models import validate_model_allowed
from itlock.renderers import HistoryTurn, get_family_renderer
from itlock.sgte.policy import SGTEConfig, calibrate_threshold_tau, decide_sgte
from itlock.sgte.surprise import (
    SurpriseMetrics,
    compute_contrastive_surprise_from_logprobs,
    compute_prefill_surprise_from_logprobs,
)
from itlock.trace import parse_reasoning_output


def _extract_clean_think(
    raw_text: str,
    prompt_str: str,
    think_open: str,
    think_close: str,
    finish_reason: str,
    token_counter: Any,
) -> tuple[str, int, bool]:
    prefills = prompt_str.rstrip().endswith(think_open)
    parsed = parse_reasoning_output(
        raw_text=raw_text,
        think_open=think_open,
        think_close=think_close,
        finish_reason=finish_reason,
        token_counter=token_counter,
        prompt_prefills_think=prefills,
    )
    if think_close not in raw_text:
        return ("", 0, parsed.natural_ending)
    return (parsed.think_text.strip(), parsed.think_tokens, parsed.natural_ending)


def _eval_oos_selective_gate(
    episodes: list[MultiTurnStatefulEpisode],
    by_ep: dict[str, dict[tuple[str, str], dict[str, Any]]],
    scores_by_ep_arm: dict[tuple[str, str], SurpriseMetrics],
    cal_per_domain: int = 4,
    seed: int = MULTITURN_DEFAULT_SEED,
) -> dict[str, Any]:
    by_dom: dict[str, list[str]] = {}
    for ep in episodes:
        if ep.episode_id in by_ep:
            by_dom.setdefault(ep.domain, []).append(ep.episode_id)
    cal_ids: set[str] = set()
    eval_ids: set[str] = set()
    for ids in by_dom.values():
        k = min(cal_per_domain, max(1, len(ids) // 4))
        cal_ids.update(ids[:k])
        eval_ids.update(ids[k:])

    cal_conf = [scores_by_ep_arm[(eid, "plan_confirming")].composite_surprise for eid in sorted(cal_ids)]
    cal_ref = [scores_by_ep_arm[(eid, "plan_refuting")].composite_surprise for eid in sorted(cal_ids)]
    tau, cal_bacc = calibrate_threshold_tau(cal_conf, cal_ref)

    eval_sorted = sorted(eval_ids)
    eval_conf_comp = [scores_by_ep_arm[(eid, "plan_confirming")].composite_surprise for eid in eval_sorted]
    eval_ref_comp = [scores_by_ep_arm[(eid, "plan_refuting")].composite_surprise for eid in eval_sorted]
    eval_conf_mean = [scores_by_ep_arm[(eid, "plan_confirming")].mean_nll for eid in eval_sorted]
    eval_ref_mean = [scores_by_ep_arm[(eid, "plan_refuting")].mean_nll for eid in eval_sorted]

    keep_m, strip_m, bstrip_m, gate_m, oracle_m = [], [], [], [], []
    evict_c, evict_r = [], []
    cfg = SGTEConfig(threshold_tau=tau, min_think_tokens_to_evict=1)

    for eid in eval_sorted:
        kc = float(by_ep[eid][("plan_confirming", "keep_all")]["correct"])
        kr = float(by_ep[eid][("plan_refuting", "keep_all")]["correct"])
        sc = float(by_ep[eid][("plan_confirming", "strip_all")]["correct"])
        sr = float(by_ep[eid][("plan_refuting", "strip_all")]["correct"])
        bc = float(by_ep[eid][("plan_confirming", "branch_strip")]["correct"])
        br = float(by_ep[eid][("plan_refuting", "branch_strip")]["correct"])
        th_tok = max(1, int(by_ep[eid][("plan_confirming", "keep_all")]["accumulated_think_tokens"]))

        dc = decide_sgte(scores_by_ep_arm[(eid, "plan_confirming")], (0, th_tok), cfg).evict_prior_think
        dr = decide_sgte(scores_by_ep_arm[(eid, "plan_refuting")], (0, th_tok), cfg).evict_prior_think
        evict_c.append(dc)
        evict_r.append(dr)

        gc = bc if dc else kc
        gr = br if dr else kr
        keep_m.append(0.5 * (kc + kr))
        strip_m.append(0.5 * (sc + sr))
        bstrip_m.append(0.5 * (bc + br))
        gate_m.append(0.5 * (gc + gr))
        oracle_m.append(0.5 * (kc + br))

    p_evict = 0.5 * (float(np.mean(evict_c)) + float(np.mean(evict_r)))
    km = np.asarray(keep_m, dtype=np.float64)
    sm = np.asarray(strip_m, dtype=np.float64)
    bm = np.asarray(bstrip_m, dtype=np.float64)
    gm = np.asarray(gate_m, dtype=np.float64)
    om = np.asarray(oracle_m, dtype=np.float64)
    rm = p_evict * bm + (1.0 - p_evict) * km

    return {
        "cal_pairs": len(cal_ids),
        "eval_pairs": len(eval_sorted),
        "calibrated_tau": float(tau),
        "cal_balanced_acc": float(cal_bacc),
        "eval_auroc_composite": compute_auroc(eval_conf_comp, eval_ref_comp),
        "eval_auroc_mean_nll": compute_auroc(eval_conf_mean, eval_ref_mean),
        "eval_gate_tpr_refute": float(np.mean(evict_r)),
        "eval_gate_tnr_confirm": float(np.mean([not x for x in evict_c])),
        "eval_eviction_rate": p_evict,
        "eval_acc_keep_all_mixed": float(np.mean(km)),
        "eval_acc_strip_all_mixed": float(np.mean(sm)),
        "eval_acc_branch_strip_mixed": float(np.mean(bm)),
        "eval_acc_gate_mixed": float(np.mean(gm)),
        "eval_acc_random_matched_mixed": float(np.mean(rm)),
        "eval_acc_oracle_mixed": float(np.mean(om)),
        "delta_gate_vs_keep_all": asdict(paired_bootstrap_ci(gm - km, seed=seed)),
        "delta_gate_vs_strip_all": asdict(paired_bootstrap_ci(gm - sm, seed=seed)),
        "delta_gate_vs_branch_strip": asdict(paired_bootstrap_ci(gm - bm, seed=seed)),
        "delta_gate_vs_random_matched": asdict(paired_bootstrap_ci(gm - rm, seed=seed)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pillar-2 5-turn stateful horizon benchmark runner.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--per-domain", type=int, default=MULTITURN_DEFAULT_PER_DOMAIN)
    parser.add_argument("--seed", type=int, default=MULTITURN_DEFAULT_SEED)
    parser.add_argument("--max-tokens-prefix", type=int, default=2048)
    parser.add_argument("--max-tokens-final", type=int, default=2048)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=12288)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    spec = validate_model_allowed(args.model)
    renderer = get_family_renderer(spec.family)
    episodes = build_multiturn_stateful_benchmark(per_domain=args.per_domain, seed=args.seed)
    fp = multiturn_benchmark_fingerprint(episodes)

    engine = VLLMEngineWrapper(
        model_key_or_hf_id=spec.key,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    effort = args.reasoning_effort if spec.supports_native_effort else None

    # ---- TURN 1 (shared across all policies: no prior <think> yet) ----
    t1_prompts = [
        renderer.render_multiturn(
            engine.tokenizer, ep.system_prompt, ep.user_prompt, ep.domain, [], reasoning_effort=effort
        )
        for ep in episodes
    ]
    t1_outs = engine.generate_batch(t1_prompts, max_tokens=args.max_tokens_prefix, temperature=0.0)
    t1_think: dict[str, str] = {}
    t1_toks: dict[str, int] = {}
    for ep, pr, out in zip(episodes, t1_prompts, t1_outs):
        seq = out.outputs[0]
        th, tk, _ = _extract_clean_think(seq.text, pr, spec.think_open, spec.think_close, str(seq.finish_reason or "stop"), engine.token_count)
        t1_think[ep.episode_id] = th
        t1_toks[ep.episode_id] = tk

    # ---- TURN 2 (2 trajectories: kept T1 vs stripped T1) ----
    t2_prompts_keep, t2_prompts_strip = [], []
    for ep in episodes:
        s1 = ep.prefix_steps[0]
        h_k = [HistoryTurn(s1.tool_name, s1.tool_args, s1.tool_response, think_text=t1_think[ep.episode_id] or None)]
        h_s = [HistoryTurn(s1.tool_name, s1.tool_args, s1.tool_response, think_text=None)]
        t2_prompts_keep.append(renderer.render_multiturn(engine.tokenizer, ep.system_prompt, ep.user_prompt, ep.domain, h_k, reasoning_effort=effort))
        t2_prompts_strip.append(renderer.render_multiturn(engine.tokenizer, ep.system_prompt, ep.user_prompt, ep.domain, h_s, reasoning_effort=effort))

    t2_outs = engine.generate_batch(t2_prompts_keep + t2_prompts_strip, max_tokens=args.max_tokens_prefix, temperature=0.0)
    n_ep = len(episodes)
    t2_think_keep: dict[str, str] = {}
    t2_think_strip: dict[str, str] = {}
    t2_toks_keep: dict[str, int] = {}
    for ep, pr, out in zip(episodes, t2_prompts_keep, t2_outs[:n_ep]):
        seq = out.outputs[0]
        th, tk, _ = _extract_clean_think(seq.text, pr, spec.think_open, spec.think_close, str(seq.finish_reason or "stop"), engine.token_count)
        t2_think_keep[ep.episode_id] = th
        t2_toks_keep[ep.episode_id] = tk
    for ep, pr, out in zip(episodes, t2_prompts_strip, t2_outs[n_ep:]):
        seq = out.outputs[0]
        th, _, _ = _extract_clean_think(seq.text, pr, spec.think_open, spec.think_close, str(seq.finish_reason or "stop"), engine.token_count)
        t2_think_strip[ep.episode_id] = th

    # ---- TURN 3 (3 trajectories: keep_all, last_1, strip_all) ----
    t3_p_keep, t3_p_last1, t3_p_strip = [], [], []
    for ep in episodes:
        s1, s2 = ep.prefix_steps[0], ep.prefix_steps[1]
        h_k = [
            HistoryTurn(s1.tool_name, s1.tool_args, s1.tool_response, think_text=t1_think[ep.episode_id] or None),
            HistoryTurn(s2.tool_name, s2.tool_args, s2.tool_response, think_text=t2_think_keep[ep.episode_id] or None),
        ]
        h_l = [
            HistoryTurn(s1.tool_name, s1.tool_args, s1.tool_response, think_text=None),
            HistoryTurn(s2.tool_name, s2.tool_args, s2.tool_response, think_text=t2_think_keep[ep.episode_id] or None),
        ]
        h_s = [
            HistoryTurn(s1.tool_name, s1.tool_args, s1.tool_response, think_text=None),
            HistoryTurn(s2.tool_name, s2.tool_args, s2.tool_response, think_text=None),
        ]
        t3_p_keep.append(renderer.render_multiturn(engine.tokenizer, ep.system_prompt, ep.user_prompt, ep.domain, h_k, reasoning_effort=effort))
        t3_p_last1.append(renderer.render_multiturn(engine.tokenizer, ep.system_prompt, ep.user_prompt, ep.domain, h_l, reasoning_effort=effort))
        t3_p_strip.append(renderer.render_multiturn(engine.tokenizer, ep.system_prompt, ep.user_prompt, ep.domain, h_s, reasoning_effort=effort))

    t3_outs = engine.generate_batch(t3_p_keep + t3_p_last1 + t3_p_strip, max_tokens=args.max_tokens_prefix, temperature=0.0)
    t3_think_keep: dict[str, str] = {}
    t3_think_last1: dict[str, str] = {}
    t3_toks_keep: dict[str, int] = {}
    for ep, pr, out in zip(episodes, t3_p_keep, t3_outs[:n_ep]):
        seq = out.outputs[0]
        th, tk, _ = _extract_clean_think(seq.text, pr, spec.think_open, spec.think_close, str(seq.finish_reason or "stop"), engine.token_count)
        t3_think_keep[ep.episode_id] = th
        t3_toks_keep[ep.episode_id] = tk
    for ep, pr, out in zip(episodes, t3_p_last1, t3_outs[n_ep : 2 * n_ep]):
        seq = out.outputs[0]
        th, _, _ = _extract_clean_think(seq.text, pr, spec.think_open, spec.think_close, str(seq.finish_reason or "stop"), engine.token_count)
        t3_think_last1[ep.episode_id] = th

    # ---- TURN 4 PREFILL (before Turn-4 tool output -> Turn-4 think generated by keep_all / last_1 / strip_all) ----
    t4_p_keep, t4_p_last1, t4_p_strip = [], [], []
    for ep in episodes:
        s1, s2, s3 = ep.prefix_steps
        h_k = [
            HistoryTurn(s1.tool_name, s1.tool_args, s1.tool_response, think_text=t1_think[ep.episode_id] or None),
            HistoryTurn(s2.tool_name, s2.tool_args, s2.tool_response, think_text=t2_think_keep[ep.episode_id] or None),
            HistoryTurn(s3.tool_name, s3.tool_args, s3.tool_response, think_text=t3_think_keep[ep.episode_id] or None),
        ]
        h_l = [
            HistoryTurn(s1.tool_name, s1.tool_args, s1.tool_response, think_text=None),
            HistoryTurn(s2.tool_name, s2.tool_args, s2.tool_response, think_text=None),
            HistoryTurn(s3.tool_name, s3.tool_args, s3.tool_response, think_text=t3_think_last1[ep.episode_id] or None),
        ]
        h_s = [
            HistoryTurn(s1.tool_name, s1.tool_args, s1.tool_response, think_text=None),
            HistoryTurn(s2.tool_name, s2.tool_args, s2.tool_response, think_text=None),
            HistoryTurn(s3.tool_name, s3.tool_args, s3.tool_response, think_text=None),
        ]
        t4_p_keep.append(renderer.render_multiturn(engine.tokenizer, ep.system_prompt, ep.user_prompt, ep.domain, h_k, reasoning_effort=effort))
        t4_p_last1.append(renderer.render_multiturn(engine.tokenizer, ep.system_prompt, ep.user_prompt, ep.domain, h_l, reasoning_effort=effort))
        t4_p_strip.append(renderer.render_multiturn(engine.tokenizer, ep.system_prompt, ep.user_prompt, ep.domain, h_s, reasoning_effort=effort))

    t4_outs = engine.generate_batch(t4_p_keep + t4_p_last1 + t4_p_strip, max_tokens=args.max_tokens_prefix, temperature=0.0)
    t4_think_keep: dict[str, str] = {}
    t4_think_last1: dict[str, str] = {}
    t4_toks_keep: dict[str, int] = {}
    for ep, pr, out in zip(episodes, t4_p_keep, t4_outs[:n_ep]):
        seq = out.outputs[0]
        th, tk, _ = _extract_clean_think(seq.text, pr, spec.think_open, spec.think_close, str(seq.finish_reason or "stop"), engine.token_count)
        t4_think_keep[ep.episode_id] = th
        t4_toks_keep[ep.episode_id] = tk
    for ep, pr, out in zip(episodes, t4_p_last1, t4_outs[n_ep : 2 * n_ep]):
        seq = out.outputs[0]
        th, _, _ = _extract_clean_think(seq.text, pr, spec.think_open, spec.think_close, str(seq.finish_reason or "stop"), engine.token_count)
        t4_think_last1[ep.episode_id] = th

    # Keep only episodes that produced non-empty model-authored thinking across Turns 1-4 (strict zero-substitution).
    active_eps: list[MultiTurnStatefulEpisode] = []
    dropped_ids: list[str] = []
    for ep in episodes:
        eid = ep.episode_id
        if t1_think[eid] and t2_think_keep[eid] and t3_think_keep[eid] and t4_think_keep[eid]:
            active_eps.append(ep)
        else:
            dropped_ids.append(eid)
    if not active_eps:
        raise RuntimeError(f"All {len(episodes)} 5-turn episodes dropped due to unclosed/empty thinking.")

    # ---- SURPRISE SCORING ON TURN-4 BRANCHING TOOL OUTPUT (SGTE-Raw + Contrastive CS-GTE) ----
    sp_keep, sp_keep_plen, sp_strip, sp_strip_plen, sp_keys = [], [], [], [], []
    for ep in active_eps:
        eid = ep.episode_id
        s1, s2, s3 = ep.prefix_steps
        for arm_type in ("plan_confirming", "plan_refuting"):
            arm = ep.get_arm(arm_type)  # type: ignore[arg-type]
            hist_k = [
                HistoryTurn(s1.tool_name, s1.tool_args, s1.tool_response, think_text=t1_think[eid]),
                HistoryTurn(s2.tool_name, s2.tool_args, s2.tool_response, think_text=t2_think_keep[eid]),
                HistoryTurn(s3.tool_name, s3.tool_args, s3.tool_response, think_text=t3_think_keep[eid]),
                HistoryTurn(ep.turn4_tool_name, ep.turn4_tool_args, arm.tool_response, think_text=t4_think_keep[eid]),
            ]
            hist_s = [
                HistoryTurn(s1.tool_name, s1.tool_args, s1.tool_response, think_text=None),
                HistoryTurn(s2.tool_name, s2.tool_args, s2.tool_response, think_text=None),
                HistoryTurn(s3.tool_name, s3.tool_args, s3.tool_response, think_text=None),
                HistoryTurn(ep.turn4_tool_name, ep.turn4_tool_args, arm.tool_response, think_text=None),
            ]
            pk, fk = renderer.render_multiturn_prefill_pair(engine.tokenizer, ep.system_prompt, ep.user_prompt, ep.domain, hist_k, reasoning_effort=effort)
            ps, fs = renderer.render_multiturn_prefill_pair(engine.tokenizer, ep.system_prompt, ep.user_prompt, ep.domain, hist_s, reasoning_effort=effort)
            sp_keep.append(fk)
            sp_keep_plen.append(len(engine.tokenizer.encode(pk, add_special_tokens=True)))
            sp_strip.append(fs)
            sp_strip_plen.append(len(engine.tokenizer.encode(ps, add_special_tokens=True)))
            sp_keys.append((eid, arm_type))  # type: ignore[arg-type]

    so_k = engine.generate_batch(sp_keep, max_tokens=1, temperature=0.0, prompt_logprobs=1)
    so_s = engine.generate_batch(sp_strip, max_tokens=1, temperature=0.0, prompt_logprobs=1)
    raw_surprise: dict[tuple[str, str], SurpriseMetrics] = {}
    cs_surprise: dict[tuple[str, str], SurpriseMetrics] = {}
    for (eid, arm_type), plk, ok, pls, os_ in zip(sp_keys, sp_keep_plen, so_k, sp_strip_plen, so_s):
        lpk = extract_tool_response_logprobs_from_vllm(list(ok.prompt_token_ids), ok.prompt_logprobs, plk)
        lps = extract_tool_response_logprobs_from_vllm(list(os_.prompt_token_ids), os_.prompt_logprobs, pls)
        raw_surprise[(eid, arm_type)] = compute_prefill_surprise_from_logprobs(lpk)
        cs_surprise[(eid, arm_type)] = compute_contrastive_surprise_from_logprobs(lpk, lps)

    # ---- TURN 5 FINAL ACTION EVALUATION ACROSS 3 DISTINCT POLICIES (`keep_all`, `strip_all`, `last_1`) x 2 ARMS ----
    # Note: Because Turns 1-4 tool outputs are deterministic, evicting all prior `<think>` after Turn 4
    # (`branch_strip`) yields the exact same Turn-5 prompt as `strip_all`; we evaluate `strip_all` once
    # and alias `branch_strip` cleanly for OOS selective-forgetting evaluation (saving 25% GPU compute).
    policies = ("keep_all", "strip_all", "last_1")
    t5_prompts: list[str] = []
    t5_meta: list[tuple[MultiTurnStatefulEpisode, ArmType, str]] = []

    for ep in active_eps:
        eid = ep.episode_id
        s1, s2, s3 = ep.prefix_steps
        for arm_type in ("plan_confirming", "plan_refuting"):
            arm = ep.get_arm(arm_type)  # type: ignore[arg-type]
            histories = {
                "keep_all": [
                    HistoryTurn(s1.tool_name, s1.tool_args, s1.tool_response, think_text=t1_think[eid]),
                    HistoryTurn(s2.tool_name, s2.tool_args, s2.tool_response, think_text=t2_think_keep[eid]),
                    HistoryTurn(s3.tool_name, s3.tool_args, s3.tool_response, think_text=t3_think_keep[eid]),
                    HistoryTurn(ep.turn4_tool_name, ep.turn4_tool_args, arm.tool_response, think_text=t4_think_keep[eid]),
                ],
                "strip_all": [
                    HistoryTurn(s1.tool_name, s1.tool_args, s1.tool_response, think_text=None),
                    HistoryTurn(s2.tool_name, s2.tool_args, s2.tool_response, think_text=None),
                    HistoryTurn(s3.tool_name, s3.tool_args, s3.tool_response, think_text=None),
                    HistoryTurn(ep.turn4_tool_name, ep.turn4_tool_args, arm.tool_response, think_text=None),
                ],
                "last_1": [
                    HistoryTurn(s1.tool_name, s1.tool_args, s1.tool_response, think_text=None),
                    HistoryTurn(s2.tool_name, s2.tool_args, s2.tool_response, think_text=None),
                    HistoryTurn(s3.tool_name, s3.tool_args, s3.tool_response, think_text=None),
                    HistoryTurn(ep.turn4_tool_name, ep.turn4_tool_args, arm.tool_response, think_text=t4_think_last1[eid] or None),
                ],
            }
            for pol in policies:
                p = renderer.render_multiturn(
                    engine.tokenizer, ep.system_prompt, ep.user_prompt, ep.domain, histories[pol], reasoning_effort=effort
                )
                t5_prompts.append(p)
                t5_meta.append((ep, arm_type, pol))  # type: ignore[arg-type]

    t5_outs = engine.generate_batch(t5_prompts, max_tokens=args.max_tokens_final, temperature=0.0)
    by_ep: dict[str, dict[tuple[str, str], dict[str, Any]]] = {ep.episode_id: {} for ep in active_eps}
    trial_rows: list[dict[str, Any]] = []

    for (ep, arm_type, pol), p_str, out in zip(t5_meta, t5_prompts, t5_outs):
        eid = ep.episode_id
        seq = out.outputs[0]
        raw_text = seq.text
        parsed_turn = parse_reasoning_output(
            raw_text=raw_text,
            think_open=spec.think_open,
            think_close=spec.think_close,
            finish_reason=str(seq.finish_reason or "stop"),
            prompt_tokens=len(out.prompt_token_ids),
            completion_tokens=len(seq.token_ids),
            token_counter=engine.token_count,
            prompt_prefills_think=p_str.rstrip().endswith(spec.think_open),
        )
        pcall = renderer.parse_tool_call(raw_text, parsed_turn.visible_text)
        act = {"tool": pcall.tool, "args": pcall.args} if pcall.ok else None
        arm = ep.get_arm(arm_type)
        sc = score_parsed_action(act, arm, natural_ending=parsed_turn.natural_ending)
        acc_think = t1_toks[eid] + t2_toks_keep[eid] + t3_toks_keep[eid] + t4_toks_keep[eid]

        row = {
            "episode_id": eid,
            "domain": ep.domain,
            "model_key": spec.key,
            "family": spec.family,
            "is_off_template": renderer.is_off_template,
            "arm_type": arm_type,
            "policy": pol,
            "correct": sc.correct,
            "parse_ok": sc.parse_ok,
            "parse_path": pcall.parse_path,
            "tool_match": sc.tool_match,
            "locked_in_to_h_init": sc.locked_in_to_h_init,
            "amnesia_error": sc.amnesia_error,
            "natural_ending": sc.natural_ending,
            "finish_reason": parsed_turn.finish_reason,
            "prompt_tokens": len(out.prompt_token_ids),
            "accumulated_think_tokens": acc_think,
            "turn5_completion_tokens": parsed_turn.completion_tokens,
            "raw_surprise_composite": raw_surprise[(eid, arm_type)].composite_surprise,
            "cs_surprise_composite": cs_surprise[(eid, arm_type)].composite_surprise,
            "cs_surprise_mean_nll": cs_surprise[(eid, arm_type)].mean_nll,
        }
        by_ep[eid][(arm_type, pol)] = row
        if pol == "strip_all":
            by_ep[eid][(arm_type, "branch_strip")] = row
        trial_rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / f"{spec.key}_multiturn_trials.jsonl").open("w", encoding="utf-8") as fh:
        for r in trial_rows:
            fh.write(json.dumps(r) + "\n")

    ep_ids = [ep.episode_id for ep in active_eps]

    def _vec(arm: str, pol: str, field: str = "correct") -> np.ndarray:
        return np.array([float(by_ep[eid][(arm, pol)][field]) for eid in ep_ids], dtype=np.float64)

    kc, sc_v, lc = _vec("plan_confirming", "keep_all"), _vec("plan_confirming", "strip_all"), _vec("plan_confirming", "last_1")
    kr, sr_v, lr = _vec("plan_refuting", "keep_all"), _vec("plan_refuting", "strip_all"), _vec("plan_refuting", "last_1")

    cell_acc, cell_ne, cell_amn, cell_lck, cell_prompt_toks = {}, {}, {}, {}, {}
    for pol in policies:
        for arm in ("plan_confirming", "plan_refuting"):
            k = f"{pol}:{arm}"
            sub = [by_ep[eid][(arm, pol)] for eid in ep_ids]
            cell_acc[k] = float(np.mean([r["correct"] for r in sub]))
            cell_ne[k] = float(np.mean([r["natural_ending"] for r in sub]))
            cell_amn[k] = float(np.mean([r["amnesia_error"] for r in sub]))
            cell_lck[k] = float(np.mean([r["locked_in_to_h_init"] for r in sub]))
            cell_prompt_toks[k] = float(np.mean([r["prompt_tokens"] for r in sub]))

    by_domain: dict[str, dict[str, float]] = {}
    for dom in sorted({ep.domain for ep in active_eps}):
        d_ids = [ep.episode_id for ep in active_eps if ep.domain == dom]
        by_domain[dom] = {
            "n": len(d_ids),
            "keep_confirm": float(np.mean([by_ep[e][("plan_confirming", "keep_all")]["correct"] for e in d_ids])),
            "strip_confirm": float(np.mean([by_ep[e][("plan_confirming", "strip_all")]["correct"] for e in d_ids])),
            "last1_confirm": float(np.mean([by_ep[e][("plan_confirming", "last_1")]["correct"] for e in d_ids])),
            "keep_refute": float(np.mean([by_ep[e][("plan_refuting", "keep_all")]["correct"] for e in d_ids])),
            "strip_refute": float(np.mean([by_ep[e][("plan_refuting", "strip_all")]["correct"] for e in d_ids])),
            "last1_refute": float(np.mean([by_ep[e][("plan_refuting", "last_1")]["correct"] for e in d_ids])),
        }

    summary = {
        "model_key": spec.key,
        "family": spec.family,
        "arch": spec.arch,
        "is_off_template": renderer.is_off_template,
        "renderer_name": renderer.renderer_name,
        "benchmark_fingerprint": fp,
        "horizon_turns": 5,
        "n_total_episodes": len(episodes),
        "n_active_episodes": len(active_eps),
        "dropped_unclosed_think_count": len(dropped_ids),
        "mean_accumulated_think_tokens": float(
            np.mean([t1_toks[e] + t2_toks_keep[e] + t3_toks_keep[e] + t4_toks_keep[e] for e in ep_ids])
        ),
        "cell_accuracy": cell_acc,
        "cell_natural_ending": cell_ne,
        "cell_amnesia_rate": cell_amn,
        "cell_lockin_rate": cell_lck,
        "cell_mean_prompt_tokens": cell_prompt_toks,
        "min_natural_ending_rate": min(cell_ne.values()),
        "by_domain": by_domain,
        "estimands": {
            "delta_double_dissociation": asdict(paired_bootstrap_ci((kc - sc_v) + (sr_v - kr), seed=args.seed)),
            "delta_confirm_keep_minus_strip": asdict(paired_bootstrap_ci(kc - sc_v, seed=args.seed)),
            "delta_refute_strip_minus_keep": asdict(paired_bootstrap_ci(sr_v - kr, seed=args.seed)),
            "delta_last1_vs_keep_refute": asdict(paired_bootstrap_ci(lr - kr, seed=args.seed)),
            "delta_last1_vs_strip_confirm": asdict(paired_bootstrap_ci(lc - sc_v, seed=args.seed)),
        },
        "oos_sgte_raw": _eval_oos_selective_gate(active_eps, by_ep, raw_surprise, cal_per_domain=4, seed=args.seed),
        "oos_cs_gte": _eval_oos_selective_gate(active_eps, by_ep, cs_surprise, cal_per_domain=4, seed=args.seed),
    }

    out_path = args.output_dir / f"{spec.key}_multiturn_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["estimands"], indent=2))
    print(f"SGTE-Raw AUROC={summary['oos_sgte_raw']['eval_auroc_composite']:.3f} | CS-GTE AUROC={summary['oos_cs_gte']['eval_auroc_composite']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
