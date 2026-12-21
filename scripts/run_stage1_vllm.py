#!/usr/bin/env python3
"""Stage-1 GPU Runner (vLLM 0.11.2): 256-pair Controlled Suite + Sunk-Length Sweep + 100-Task BFCL-v3."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from itlock.benchmark import DEFAULT_PER_DOMAIN, DEFAULT_SEED, benchmark_fingerprint, build_stage1_benchmark
from itlock.benchmark.bfcl_multiturn import (
    BFCL_SYSTEM_PROMPT,
    BFCLMultiTurnItem,
    load_bfcl_v3_stage1_slice,
    score_bfcl_turn2,
)
from itlock.eval.stats import paired_bootstrap_ci
from itlock.eval.vllm_backend import (
    VLLMStage1Engine,
    compute_auroc,
    extract_tool_response_logprobs_from_vllm,
    render_chat_prompt,
)
from itlock.models import validate_model_allowed
from itlock.sgte.policy import SGTEConfig, calibrate_threshold_tau, decide_sgte
from itlock.sgte.surprise import SurpriseMetrics, compute_prefill_surprise_from_logprobs
from itlock.trace import (
    ConditionName,
    build_turn2_messages,
    format_interleaved_assistant,
    parse_reasoning_output,
)


def run_bfcl_slice(
    engine: VLLMStage1Engine,
    items: list[BFCLMultiTurnItem],
    output_dir: Path,
) -> dict[str, Any]:
    """Run the 100-task official BFCL-v3 Multi-Turn slice across keep/strip/third_party/SGTE."""
    spec = engine.spec

    # 1. Turn-1 generation for all 100 tasks.
    t1_prompts = []
    for it in items:
        u1 = (
            f"Environment classes: {list(it.involved_classes)}\n"
            f"Initial state: {it.initial_config_summary}\n\n"
            f"User request (Turn 1): {it.turn1_user_prompt}"
        )
        t1_prompts.append(
            render_chat_prompt(
                engine.tokenizer,
                [
                    {"role": "system", "content": BFCL_SYSTEM_PROMPT},
                    {"role": "user", "content": u1},
                ],
                add_generation_prompt=True,
            )
        )

    t1_outs = engine.generate_batch(t1_prompts, max_tokens=1536, temperature=0.0)
    t1_thinks: list[str] = []
    t1_calls: list[str] = []
    for it, out in zip(items, t1_outs):
        seq = out.outputs[0]
        p = parse_reasoning_output(
            raw_text=seq.text,
            think_open=spec.think_open,
            think_close=spec.think_close,
            finish_reason=str(seq.finish_reason or "stop"),
            token_counter=engine.token_count,
        )
        t1_thinks.append(p.think_text or f"Planning Turn 1 calls for {it.item_id}: {list(it.turn1_ground_truth_calls)}.")
        gt_call_str = "```python\n" + ("\n".join(it.turn1_ground_truth_calls) if it.turn1_ground_truth_calls else "NO_TOOL_CALL") + "\n```"
        t1_calls.append(gt_call_str)

    # 2. Free prefill surprise on Turn-1 tool feedback.
    s_prompts: list[str] = []
    s_plens: list[int] = []
    for it, th, c_str in zip(items, t1_thinks, t1_calls):
        u1 = (
            f"Environment classes: {list(it.involved_classes)}\n"
            f"Initial state: {it.initial_config_summary}\n\n"
            f"User request (Turn 1): {it.turn1_user_prompt}"
        )
        prefix_msgs = [
            {"role": "system", "content": BFCL_SYSTEM_PROMPT},
            {"role": "user", "content": u1},
            {
                "role": "assistant",
                "content": format_interleaved_assistant(
                    th, c_str, think_open=spec.think_open, think_close=spec.think_close
                ),
            },
        ]
        ptext = render_chat_prompt(engine.tokenizer, prefix_msgs, add_generation_prompt=False)
        plen = len(engine.tokenizer.encode(ptext, add_special_tokens=True))
        full_msgs = prefix_msgs + [{"role": "tool", "content": it.turn1_tool_feedback}]
        ftext = render_chat_prompt(engine.tokenizer, full_msgs, add_generation_prompt=False)
        s_prompts.append(ftext)
        s_plens.append(plen)

    s_outs = engine.generate_batch(s_prompts, max_tokens=1, temperature=0.0, prompt_logprobs=1)
    surprises: list[SurpriseMetrics] = []
    for plen, out in zip(s_plens, s_outs):
        lps = extract_tool_response_logprobs_from_vllm(
            list(out.prompt_token_ids), out.prompt_logprobs, plen
        )
        surprises.append(compute_prefill_surprise_from_logprobs(lps))

    # 3. Turn-2 generation across {keep_think, strip_think, third_party_control}.
    conds: tuple[ConditionName, ...] = ("keep_think", "strip_think", "third_party_control")
    t2_prompts: list[str] = []
    t2_meta: list[tuple[int, BFCLMultiTurnItem, ConditionName]] = []
    for idx, (it, th, c_str) in enumerate(zip(items, t1_thinks, t1_calls)):
        u1 = (
            f"Environment classes: {list(it.involved_classes)}\n"
            f"Initial state: {it.initial_config_summary}\n\n"
            f"User request (Turn 1): {it.turn1_user_prompt}"
        )
        for cond in conds:
            bundle = build_turn2_messages(
                system_prompt=BFCL_SYSTEM_PROMPT,
                user_prompt=u1,
                turn1_think=th,
                turn1_call=c_str,
                tool_response=it.turn1_tool_feedback,
                condition=cond,
                hypothesis_summary=f"Assumed standard environment tools for {list(it.involved_classes)}.",
                model_spec=spec,
                counter=engine.token_count,
            )
            t2_prompts.append(render_chat_prompt(engine.tokenizer, bundle.messages, add_generation_prompt=True))
            t2_meta.append((idx, it, cond))

    t2_outs = engine.generate_batch(t2_prompts, max_tokens=2048, temperature=0.0)
    results_by_idx: dict[int, dict[str, dict[str, Any]]] = {i: {} for i in range(len(items))}
    raw_rows: list[dict[str, Any]] = []

    for (idx, it, cond), out in zip(t2_meta, t2_outs):
        seq = out.outputs[0]
        p = parse_reasoning_output(
            raw_text=seq.text,
            think_open=spec.think_open,
            think_close=spec.think_close,
            finish_reason=str(seq.finish_reason or "stop"),
            token_counter=engine.token_count,
        )
        exact_ok, name_ok = score_bfcl_turn2(p.visible_text, it.turn2_ground_truth_calls)
        row = {
            "item_id": it.item_id,
            "category": it.category,
            "turn_kind": it.turn_kind,
            "condition": cond,
            "exact_match": exact_ok,
            "func_name_match": name_ok,
            "natural_ending": p.natural_ending,
            "finish_reason": p.finish_reason,
            "surprise_composite": surprises[idx].composite_surprise,
            "turn1_think_tokens": engine.token_count(t1_thinks[idx]),
        }
        results_by_idx[idx][cond] = row
        raw_rows.append(row)

    with (output_dir / f"{spec.key}_bfcl100_trials.jsonl").open("w", encoding="utf-8") as fh:
        for r in raw_rows:
            fh.write(json.dumps(r) + "\n")

    # 4. Out-of-sample calibrated SGTE on BFCL (first 10 confirming + 10 refuting -> eval on remaining 80).
    conf_idx = [i for i, it in enumerate(items) if it.turn_kind == "confirming"]
    ref_idx = [i for i, it in enumerate(items) if it.turn_kind == "refuting"]
    cal_c = conf_idx[:10]
    cal_r = ref_idx[:10]
    eval_c = conf_idx[10:]
    eval_r = ref_idx[10:]

    tau, cal_bacc = calibrate_threshold_tau(
        [surprises[i].composite_surprise for i in cal_c],
        [surprises[i].composite_surprise for i in cal_r],
    )
    cfg = SGTEConfig(threshold_tau=tau, min_think_tokens_to_evict=1)

    eval_all = eval_c + eval_r
    keep_exact = np.array([float(results_by_idx[i]["keep_think"]["exact_match"]) for i in eval_all])
    strip_exact = np.array([float(results_by_idx[i]["strip_think"]["exact_match"]) for i in eval_all])
    keep_name = np.array([float(results_by_idx[i]["keep_think"]["func_name_match"]) for i in eval_all])
    strip_name = np.array([float(results_by_idx[i]["strip_think"]["func_name_match"]) for i in eval_all])

    sgte_exact_l = []
    sgte_name_l = []
    for i in eval_all:
        dec = decide_sgte(surprises[i], prior_think_span=(0, max(1, engine.token_count(t1_thinks[i]))), config=cfg)
        c_key = "strip_think" if dec.evict_prior_think else "keep_think"
        sgte_exact_l.append(float(results_by_idx[i][c_key]["exact_match"]))
        sgte_name_l.append(float(results_by_idx[i][c_key]["func_name_match"]))

    sgte_exact = np.array(sgte_exact_l)
    sgte_name = np.array(sgte_name_l)

    def _mean_cell(idxs: list[int], cond: str, field: str) -> float:
        return float(np.mean([float(results_by_idx[i][cond][field]) for i in idxs])) if idxs else 0.0

    return {
        "n_total": len(items),
        "n_confirming": len(conf_idx),
        "n_refuting": len(ref_idx),
        "calibrated_tau": tau,
        "cal_balanced_acc": cal_bacc,
        "eval_auroc": compute_auroc(
            [surprises[i].composite_surprise for i in eval_c],
            [surprises[i].composite_surprise for i in eval_r],
        ),
        "exact_match": {
            "keep_confirm": _mean_cell(conf_idx, "keep_think", "exact_match"),
            "strip_confirm": _mean_cell(conf_idx, "strip_think", "exact_match"),
            "keep_refute": _mean_cell(ref_idx, "keep_think", "exact_match"),
            "strip_refute": _mean_cell(ref_idx, "strip_think", "exact_match"),
            "third_party_refute": _mean_cell(ref_idx, "third_party_control", "exact_match"),
            "eval_keep_mixed": float(np.mean(keep_exact)),
            "eval_strip_mixed": float(np.mean(strip_exact)),
            "eval_sgte_mixed": float(np.mean(sgte_exact)),
            "delta_sgte_vs_keep": asdict(paired_bootstrap_ci(sgte_exact - keep_exact)),
            "delta_sgte_vs_strip": asdict(paired_bootstrap_ci(sgte_exact - strip_exact)),
        },
        "func_name_match": {
            "keep_confirm": _mean_cell(conf_idx, "keep_think", "func_name_match"),
            "strip_confirm": _mean_cell(conf_idx, "strip_think", "func_name_match"),
            "keep_refute": _mean_cell(ref_idx, "keep_think", "func_name_match"),
            "strip_refute": _mean_cell(ref_idx, "strip_think", "func_name_match"),
            "third_party_refute": _mean_cell(ref_idx, "third_party_control", "func_name_match"),
            "eval_keep_mixed": float(np.mean(keep_name)),
            "eval_strip_mixed": float(np.mean(strip_name)),
            "eval_sgte_mixed": float(np.mean(sgte_name)),
        },
        "natural_ending_rates": {
            f"{cond}:{kind}": _mean_cell(conf_idx if kind == "confirming" else ref_idx, cond, "natural_ending")
            for cond in conds
            for kind in ("confirming", "refuting")
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-1 vLLM Runner (256 pairs + sunk sweep + BFCL-v3 100).")
    parser.add_argument("--model", required=True, help="Allowlisted model key (Qwen strictly banned).")
    parser.add_argument("--per-domain", type=int, default=DEFAULT_PER_DOMAIN)
    parser.add_argument("--sunk-sweep-per-domain", type=int, default=16)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bfcl-cache-dir", type=Path, required=True)
    parser.add_argument("--skip-bfcl", action="store_true")
    parser.add_argument("--skip-sunk-sweep", action="store_true")
    args = parser.parse_args(argv)

    spec = validate_model_allowed(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    episodes = build_stage1_benchmark(per_domain=args.per_domain, seed=args.seed)
    fp = benchmark_fingerprint(episodes)

    engine = VLLMStage1Engine(model_key_or_hf_id=spec.key)

    report: dict[str, Any] = {
        "model_key": spec.key,
        "family": spec.family,
        "arch": spec.arch,
        "benchmark_fingerprint": fp,
        "controlled_medium": engine.run_controlled_suite(
            episodes=episodes,
            sunk_tier="medium",
            output_dir=args.output_dir,
        ),
    }

    # Sunk-thinking dose-response sweep (short & extended on stratified subset).
    if not args.skip_sunk_sweep:
        sweep_eps = build_stage1_benchmark(per_domain=args.sunk_sweep_per_domain, seed=args.seed)
        report["sunk_sweep_short"] = engine.run_controlled_suite(
            episodes=sweep_eps,
            sunk_tier="short",
            output_dir=args.output_dir,
        )
        report["sunk_sweep_extended"] = engine.run_controlled_suite(
            episodes=sweep_eps,
            sunk_tier="extended",
            output_dir=args.output_dir,
        )

    # Real 100-task BFCL-v3 Multi-Turn slice.
    if not args.skip_bfcl:
        bfcl_items = load_bfcl_v3_stage1_slice(cache_dir=args.bfcl_cache_dir)
        report["bfcl_v3_100"] = run_bfcl_slice(engine, bfcl_items, args.output_dir)

    out_path = args.output_dir / f"{spec.key}_stage1_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote Stage-1 report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
