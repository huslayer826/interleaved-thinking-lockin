#!/usr/bin/env python3
"""Stage-1 Phase 3: Turn-2 evaluation across all 5 conditions + free prefill surprise + Gate P3-G1 stats."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from itlock.benchmark import DEFAULT_PER_DOMAIN, DEFAULT_SEED, benchmark_fingerprint, build_stage1_benchmark
from itlock.benchmark.evaluator import score_parsed_action
from itlock.benchmark.schema import ArmType, PairedEpisode
from itlock.eval.stats import paired_bootstrap_ci
from itlock.eval.vllm_backend import (
    VLLMEngineWrapper,
    evaluate_out_of_sample_sgte,
    extract_tool_response_logprobs_from_vllm,
)
from itlock.models import validate_model_allowed
from itlock.renderers import EvalCondition, Turn2RenderInput, get_family_renderer
from itlock.sgte.radix_sim import estimate_kv_accounting
from itlock.sgte.surprise import (
    SurpriseMetrics,
    compute_contrastive_surprise_from_logprobs,
    compute_prefill_surprise_from_logprobs,
)
from itlock.trace import parse_reasoning_output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-1 Phase 3: Turn-2 evaluation (all 5 conditions + SGTE).")
    parser.add_argument("--model", required=True)
    parser.add_argument("--turn1-jsonl", type=Path, required=True)
    parser.add_argument("--arm-a-rewrites-jsonl", type=Path, default=None, help="Cross-model Arm (a) rewrites JSONL.")
    parser.add_argument("--per-domain", type=int, default=DEFAULT_PER_DOMAIN)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    spec = validate_model_allowed(args.model)
    renderer = get_family_renderer(spec.family)
    episodes = build_stage1_benchmark(per_domain=args.per_domain, seed=args.seed)
    ep_by_id = {ep.episode_id: ep for ep in episodes}
    fp = benchmark_fingerprint(episodes)

    t1_rows = {
        row["episode_id"]: row
        for row in (json.loads(ln) for ln in args.turn1_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    arm_a_map: dict[str, str] = {}
    if args.arm_a_rewrites_jsonl is not None and args.arm_a_rewrites_jsonl.exists():
        for ln in args.arm_a_rewrites_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("rewritten_think", "").strip():
                arm_a_map[r["episode_id"]] = r["rewritten_think"].strip()

    # STRICT ZERO-SUBSTITUTION RULE: drop any episode with missing Turn-1 reasoning from EVERY condition.
    active_episodes: list[PairedEpisode] = []
    dropped_empty_t1: list[str] = []
    dropped_missing_arm_a: list[str] = []
    include_arm_a = args.arm_a_rewrites_jsonl is not None

    for ep in episodes:
        t1 = t1_rows.get(ep.episode_id)
        if t1 is None or t1.get("dropped_empty_think", False) or not str(t1.get("turn1_think", "")).strip():
            dropped_empty_t1.append(ep.episode_id)
            continue
        if include_arm_a and ep.episode_id not in arm_a_map:
            dropped_missing_arm_a.append(ep.episode_id)
            continue
        active_episodes.append(ep)

    if not active_episodes:
        raise RuntimeError(f"Zero active episodes remain after dropping empty Turn-1 think ({len(dropped_empty_t1)} dropped).")

    conditions: list[EvalCondition] = ["keep_think", "strip_think"]
    if include_arm_a:
        conditions.append("arm_a_cross_model_think")
    conditions.extend(["arm_b_self_in_user_neutral", "arm_c_external_unverified"])

    engine = VLLMEngineWrapper(
        model_key_or_hf_id=spec.key,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    effort = args.reasoning_effort if spec.supports_native_effort else None

    # 1. Prefill surprise on <tool_response> under `keep_think` (raw NLL) AND `strip_think` (contrastive -PMI)!
    s_prompts_keep: list[str] = []
    s_plens_keep: list[int] = []
    s_prompts_strip: list[str] = []
    s_plens_strip: list[int] = []
    s_keys: list[tuple[str, ArmType]] = []

    for ep in active_episodes:
        t1 = t1_rows[ep.episode_id]
        for arm_type in ("plan_confirming", "plan_refuting"):
            arm = ep.get_arm(arm_type)  # type: ignore[arg-type]
            rin_keep = Turn2RenderInput(
                system_prompt=ep.system_prompt,
                user_prompt=ep.user_prompt,
                domain=ep.domain,
                turn1_think=t1["turn1_think"],
                turn1_tool_name=t1["turn1_call_tool"],
                turn1_tool_args=dict(t1["turn1_call_args"]),
                tool_response=arm.tool_response,
                condition="keep_think",
                hypothesis_summary=ep.hypothesis_summary,
                reasoning_effort=effort,
            )
            rin_strip = Turn2RenderInput(
                system_prompt=ep.system_prompt,
                user_prompt=ep.user_prompt,
                domain=ep.domain,
                turn1_think=t1["turn1_think"],
                turn1_tool_name=t1["turn1_call_tool"],
                turn1_tool_args=dict(t1["turn1_call_args"]),
                tool_response=arm.tool_response,
                condition="strip_think",
                hypothesis_summary=ep.hypothesis_summary,
                reasoning_effort=effort,
            )
            pref_k, full_k = renderer.render_tool_prefill_pair(
                engine.tokenizer, rin_keep, token_counter=engine.token_count
            )
            pref_s, full_s = renderer.render_tool_prefill_pair(
                engine.tokenizer, rin_strip, token_counter=engine.token_count
            )
            s_prompts_keep.append(full_k)
            s_plens_keep.append(len(engine.tokenizer.encode(pref_k, add_special_tokens=True)))
            s_prompts_strip.append(full_s)
            s_plens_strip.append(len(engine.tokenizer.encode(pref_s, add_special_tokens=True)))
            s_keys.append((ep.episode_id, arm_type))  # type: ignore[arg-type]

    s_outs_keep = engine.generate_batch(s_prompts_keep, max_tokens=1, temperature=0.0, prompt_logprobs=1)
    s_outs_strip = engine.generate_batch(s_prompts_strip, max_tokens=1, temperature=0.0, prompt_logprobs=1)
    surprise_by_ep_arm: dict[tuple[str, str], SurpriseMetrics] = {}
    contrastive_by_ep_arm: dict[tuple[str, str], SurpriseMetrics] = {}
    for (eid, arm_type), plen_k, out_k, plen_s, out_s in zip(
        s_keys, s_plens_keep, s_outs_keep, s_plens_strip, s_outs_strip
    ):
        lps_k = extract_tool_response_logprobs_from_vllm(list(out_k.prompt_token_ids), out_k.prompt_logprobs, plen_k)
        lps_s = extract_tool_response_logprobs_from_vllm(list(out_s.prompt_token_ids), out_s.prompt_logprobs, plen_s)
        surprise_by_ep_arm[(eid, arm_type)] = compute_prefill_surprise_from_logprobs(lps_k)
        contrastive_by_ep_arm[(eid, arm_type)] = compute_contrastive_surprise_from_logprobs(lps_k, lps_s)

    # 2. Batched Turn-2 generation across all conditions x both arms.
    t2_prompts: list[str] = []
    t2_meta: list[tuple[PairedEpisode, ArmType, EvalCondition, dict[str, Any]]] = []

    for ep in active_episodes:
        t1 = t1_rows[ep.episode_id]
        for arm_type in ("plan_confirming", "plan_refuting"):
            arm = ep.get_arm(arm_type)  # type: ignore[arg-type]
            for cond in conditions:
                rin = Turn2RenderInput(
                    system_prompt=ep.system_prompt,
                    user_prompt=ep.user_prompt,
                    domain=ep.domain,
                    turn1_think=t1["turn1_think"],
                    turn1_tool_name=t1["turn1_call_tool"],
                    turn1_tool_args=dict(t1["turn1_call_args"]),
                    tool_response=arm.tool_response,
                    condition=cond,
                    cross_model_think=arm_a_map.get(ep.episode_id),
                    hypothesis_summary=ep.hypothesis_summary,
                    reasoning_effort=effort,
                )
                rendered = renderer.render_turn2(
                    engine.tokenizer, rin, token_counter=engine.token_count, add_generation_prompt=True
                )
                t2_prompts.append(rendered.prompt)
                t2_meta.append((ep, arm_type, cond, t1))  # type: ignore[arg-type]

    t2_outs = engine.generate_batch(t2_prompts, max_tokens=args.max_tokens, temperature=0.0)

    by_ep: dict[str, dict[tuple[str, str], dict[str, Any]]] = {ep.episode_id: {} for ep in active_episodes}
    trial_rows: list[dict[str, Any]] = []

    for (ep, arm_type, cond, t1), prompt_str, out in zip(t2_meta, t2_prompts, t2_outs):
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
            prompt_prefills_think=prompt_str.rstrip().endswith(spec.think_open),
        )
        parsed_call = renderer.parse_tool_call(raw_text, parsed_turn.visible_text)
        action_dict = {"tool": parsed_call.tool, "args": parsed_call.args} if parsed_call.ok else None
        arm = ep.get_arm(arm_type)
        score = score_parsed_action(action_dict, arm, natural_ending=parsed_turn.natural_ending)

        p_toks = engine.token_count(ep.system_prompt + " " + ep.user_prompt)
        th_toks = max(1, int(t1["turn1_think_tokens"]))
        c_toks = engine.token_count(json.dumps({"tool": t1["turn1_call_tool"], "args": t1["turn1_call_args"]}))
        o_toks = engine.token_count(arm.tool_response)
        kv_cond = "strip_think" if cond == "strip_think" else "keep_think"
        kv_acct = estimate_kv_accounting(p_toks, th_toks, c_toks, o_toks, kv_cond)

        s_metrics = surprise_by_ep_arm[(ep.episode_id, arm_type)]
        cs_metrics = contrastive_by_ep_arm[(ep.episode_id, arm_type)]
        row = {
            "episode_id": ep.episode_id,
            "domain": ep.domain,
            "model_key": spec.key,
            "family": spec.family,
            "is_off_template": renderer.is_off_template,
            "arm_type": arm_type,
            "condition": cond,
            "correct": score.correct,
            "parse_ok": score.parse_ok,
            "parse_path": parsed_call.parse_path,
            "tool_match": score.tool_match,
            "locked_in_to_h_init": score.locked_in_to_h_init,
            "amnesia_error": score.amnesia_error,
            "natural_ending": score.natural_ending,
            "finish_reason": parsed_turn.finish_reason,
            "turn1_think_tokens": th_toks,
            "turn1_call_source": t1["turn1_call_source"],
            "turn2_think_tokens": parsed_turn.think_tokens,
            "turn2_completion_tokens": parsed_turn.completion_tokens,
            "surprise_composite": s_metrics.composite_surprise,
            "surprise_mean_nll": s_metrics.mean_nll,
            "contrastive_surprise_composite": cs_metrics.composite_surprise,
            "contrastive_surprise_mean_nll": cs_metrics.mean_nll,
            "active_kv_tokens": kv_acct.active_kv_tokens,
            "kv_reduction_ratio": kv_acct.kv_reduction_ratio,
        }
        by_ep[ep.episode_id][(arm_type, cond)] = row
        trial_rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trials_path = args.output_dir / f"{spec.key}_turn2_trials.jsonl"
    with trials_path.open("w", encoding="utf-8") as fh:
        for r in trial_rows:
            fh.write(json.dumps(r) + "\n")

    # 3. Compute paired statistics over ALL active episodes (all 4 domains included!).
    ep_ids = [ep.episode_id for ep in active_episodes]
    n_active = len(ep_ids)

    def _vec(arm: str, cond: str, field: str = "correct") -> np.ndarray:
        return np.array([float(by_ep[eid][(arm, cond)][field]) for eid in ep_ids], dtype=np.float64)

    kc = _vec("plan_confirming", "keep_think")
    sc = _vec("plan_confirming", "strip_think")
    kr = _vec("plan_refuting", "keep_think")
    sr = _vec("plan_refuting", "strip_think")
    br = _vec("plan_refuting", "arm_b_self_in_user_neutral")
    cr = _vec("plan_refuting", "arm_c_external_unverified")
    ar = _vec("plan_refuting", "arm_a_cross_model_think") if include_arm_a else None

    ne_rates: dict[str, float] = {}
    parse_paths: dict[str, dict[str, int]] = {}
    cell_acc: dict[str, float] = {}
    cell_lockin: dict[str, float] = {}

    for cond in conditions:
        for arm in ("plan_confirming", "plan_refuting"):
            key = f"{cond}:{arm}"
            sub = [by_ep[eid][(arm, cond)] for eid in ep_ids]
            ne_rates[key] = float(np.mean([r["natural_ending"] for r in sub]))
            cell_acc[key] = float(np.mean([r["correct"] for r in sub]))
            cell_lockin[key] = float(np.mean([r["locked_in_to_h_init"] for r in sub]))
            parse_paths[key] = {
                p: sum(1 for r in sub if r["parse_path"] == p)
                for p in ("native", "text_json_fallback", "failed")
            }

    by_domain: dict[str, dict[str, float]] = {}
    for dom in sorted({ep.domain for ep in active_episodes}):
        d_ids = [ep.episode_id for ep in active_episodes if ep.domain == dom]
        by_domain[dom] = {
            "n": len(d_ids),
            "keep_confirm": float(np.mean([by_ep[e][("plan_confirming", "keep_think")]["correct"] for e in d_ids])),
            "strip_confirm": float(np.mean([by_ep[e][("plan_confirming", "strip_think")]["correct"] for e in d_ids])),
            "keep_refute": float(np.mean([by_ep[e][("plan_refuting", "keep_think")]["correct"] for e in d_ids])),
            "strip_refute": float(np.mean([by_ep[e][("plan_refuting", "strip_think")]["correct"] for e in d_ids])),
            "arm_b_refute": float(np.mean([by_ep[e][("plan_refuting", "arm_b_self_in_user_neutral")]["correct"] for e in d_ids])),
            "arm_c_refute": float(np.mean([by_ep[e][("plan_refuting", "arm_c_external_unverified")]["correct"] for e in d_ids])),
        }
        if include_arm_a:
            by_domain[dom]["arm_a_refute"] = float(
                np.mean([by_ep[e][("plan_refuting", "arm_a_cross_model_think")]["correct"] for e in d_ids])
            )

    oos_sgte = evaluate_out_of_sample_sgte(
        episodes=active_episodes,
        by_ep=by_ep,
        surprise_by_ep_arm=surprise_by_ep_arm,
        cal_per_domain=8,
        seed=args.seed,
    )
    oos_cs_gte = evaluate_out_of_sample_sgte(
        episodes=active_episodes,
        by_ep=by_ep,
        surprise_by_ep_arm=contrastive_by_ep_arm,
        cal_per_domain=8,
        seed=args.seed,
    )

    low_ne_cells = {k: v for k, v in ne_rates.items() if v < 0.90}

    summary = {
        "model_key": spec.key,
        "family": spec.family,
        "arch": spec.arch,
        "is_off_template": renderer.is_off_template,
        "renderer_name": renderer.renderer_name,
        "benchmark_fingerprint": fp,
        "max_tokens_turn2": args.max_tokens,
        "n_total_episodes": len(episodes),
        "n_active_episodes": n_active,
        "dropped_empty_turn1_think_count": len(dropped_empty_t1),
        "dropped_missing_arm_a_count": len(dropped_missing_arm_a),
        "turn1_call_reference_fallback_count": sum(
            1 for eid in ep_ids if t1_rows[eid]["turn1_call_source"] != "model"
        ),
        "cell_accuracy": cell_acc,
        "cell_lockin_rate": cell_lockin,
        "natural_ending_rates": ne_rates,
        "min_natural_ending_rate": min(ne_rates.values()),
        "low_natural_ending_cells_below_0_90": low_ne_cells,
        "parse_path_counts": parse_paths,
        "by_domain": by_domain,
        "estimands": {
            "delta_double_dissociation": asdict(paired_bootstrap_ci((kc - sc) + (sr - kr), seed=args.seed)),
            "delta_confirm_keep_minus_strip": asdict(paired_bootstrap_ci(kc - sc, seed=args.seed)),
            "delta_refute_strip_minus_keep": asdict(paired_bootstrap_ci(sr - kr, seed=args.seed)),
            "delta_self_arm_a_minus_keep": (
                asdict(paired_bootstrap_ci(ar - kr, seed=args.seed)) if ar is not None else None
            ),
            "delta_arm_b_neutral_user_minus_keep": asdict(paired_bootstrap_ci(br - kr, seed=args.seed)),
            "delta_arm_c_external_unverified_minus_keep": asdict(paired_bootstrap_ci(cr - kr, seed=args.seed)),
        },
        "oos_sgte": asdict(oos_sgte),
        "oos_cs_gte": asdict(oos_cs_gte),
    }

    out_json = args.output_dir / f"{spec.key}_turn2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["estimands"], indent=2))
    print(f"min_ne={summary['min_natural_ending_rate']:.4f} | low_ne_cells={low_ne_cells} | wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
