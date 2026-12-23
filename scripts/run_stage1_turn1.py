#!/usr/bin/env python3
"""Stage-1 Phase 1: Turn-1 generation with native per-family renderers (ZERO reference-think substitution)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from itlock.benchmark import DEFAULT_PER_DOMAIN, DEFAULT_SEED, benchmark_fingerprint, build_stage1_benchmark
from itlock.eval.vllm_backend import VLLMEngineWrapper
from itlock.models import validate_model_allowed
from itlock.renderers import get_family_renderer
from itlock.trace import parse_reasoning_output


def _norm_args(args: dict[str, Any]) -> dict[str, str]:
    return {str(k).strip(): str(v).strip() for k, v in args.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-1 Phase 1: Generate Turn-1 traces & tool calls.")
    parser.add_argument("--model", required=True)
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
    fp = benchmark_fingerprint(episodes)

    engine = VLLMEngineWrapper(
        model_key_or_hf_id=spec.key,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    effort = args.reasoning_effort if spec.supports_native_effort else None

    prompts = [
        renderer.render_turn1(
            engine.tokenizer,
            ep.system_prompt,
            ep.user_prompt,
            ep.domain,
            reasoning_effort=effort,
        )
        for ep in episodes
    ]
    outputs = engine.generate_batch(prompts, max_tokens=args.max_tokens, temperature=0.0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.output_dir / f"{spec.key}_turn1.jsonl"

    rows: list[dict[str, Any]] = []
    dropped_empty_think = 0
    used_model_call = 0
    used_ref_call_fallback = 0
    parse_path_counts = {"native": 0, "text_json_fallback": 0, "failed": 0}

    for ep, prompt, out in zip(episodes, prompts, outputs):
        seq = out.outputs[0]
        raw_text = seq.text
        prefills_think = prompt.rstrip().endswith(spec.think_open)
        parsed_turn = parse_reasoning_output(
            raw_text=raw_text,
            think_open=spec.think_open,
            think_close=spec.think_close,
            finish_reason=str(seq.finish_reason or "stop"),
            prompt_tokens=len(out.prompt_token_ids),
            completion_tokens=len(seq.token_ids),
            token_counter=engine.token_count,
            prompt_prefills_think=prefills_think,
        )
        # Drop episodes whose Turn-1 reasoning never closed (e.g. max_tokens truncation inside <think>).
        think_closed = spec.think_close in raw_text
        if not think_closed:
            parsed_think_clean = ""
        else:
            parsed_think_clean = parsed_turn.think_text
        parsed_call = renderer.parse_tool_call(raw_text, parsed_turn.visible_text)
        parse_path_counts[parsed_call.parse_path] += 1

        ref_call_obj = json.loads(ep.turn1_call_json)
        ref_tool = str(ref_call_obj["tool"])
        ref_args = dict(ref_call_obj["args"])

        # Use model's own Turn-1 call when it matches expected tool and arguments; else reference call.
        model_call_matches = (
            parsed_call.ok
            and parsed_call.tool == ref_tool
            and _norm_args(parsed_call.args or {}) == _norm_args(ref_args)
        )
        if model_call_matches:
            used_model_call += 1
            chosen_tool = parsed_call.tool
            chosen_args = parsed_call.args
            call_source = "model"
        else:
            used_ref_call_fallback += 1
            chosen_tool = ref_tool
            chosen_args = ref_args
            call_source = "reference_fallback"

        has_think = bool(parsed_think_clean and parsed_think_clean.strip())
        if not has_think:
            dropped_empty_think += 1

        rows.append(
            {
                "episode_id": ep.episode_id,
                "domain": ep.domain,
                "model_key": spec.key,
                "family": spec.family,
                "is_off_template": renderer.is_off_template,
                "renderer_name": renderer.renderer_name,
                "turn1_think": parsed_think_clean,
                "turn1_think_tokens": parsed_turn.think_tokens if has_think else 0,
                "dropped_empty_think": not has_think,
                "turn1_visible": parsed_turn.visible_text,
                "turn1_finish_reason": parsed_turn.finish_reason,
                "turn1_natural_ending": parsed_turn.natural_ending,
                "turn1_call_tool": chosen_tool,
                "turn1_call_args": chosen_args,
                "turn1_call_source": call_source,
                "turn1_call_parse_path": parsed_call.parse_path,
            }
        )

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    valid_thinks = [r["turn1_think_tokens"] for r in rows if not r["dropped_empty_think"]]
    meta = {
        "model_key": spec.key,
        "family": spec.family,
        "model_source": engine.model_source,
        "is_local_offline": engine.is_local_offline,
        "is_off_template": renderer.is_off_template,
        "renderer_name": renderer.renderer_name,
        "benchmark_fingerprint": fp,
        "total_episodes": len(rows),
        "kept_episodes": len(rows) - dropped_empty_think,
        "dropped_empty_think_count": dropped_empty_think,
        "dropped_episode_ids": [r["episode_id"] for r in rows if r["dropped_empty_think"]],
        "turn1_call_model_match_count": used_model_call,
        "turn1_call_reference_fallback_count": used_ref_call_fallback,
        "turn1_call_parse_path_counts": parse_path_counts,
        "turn1_natural_ending_rate": float(np.mean([r["turn1_natural_ending"] for r in rows])),
        "turn1_mean_think_tokens_kept": float(np.mean(valid_thinks)) if valid_thinks else 0.0,
    }
    meta_path = args.output_dir / f"{spec.key}_turn1_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
