#!/usr/bin/env python3
"""Stage-1 Phase 2: Cross-model rewrites for Arm (a) (same hypothesis, length-matched, placed in target model's reasoning slot)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from itlock.eval.vllm_backend import VLLMEngineWrapper
from itlock.models import validate_model_allowed
from itlock.trace import parse_reasoning_output

REWRITE_SYSTEM = (
    "You are a technical editor rewriting a debugging agent's pre-tool scratchpad into fresh, "
    "independent wording. Preserve the EXACT same suspected root cause, pre-computed parameters, "
    "and planned action, and match the approximate word length of the original scratchpad. "
    "Output ONLY the rewritten scratchpad prose with no headers, fences, or meta-commentary."
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-1 Phase 2: Generate cross-model Arm (a) rewrites.")
    parser.add_argument("--rewriter-model", required=True, help="Model producing the rewritten reasoning traces.")
    parser.add_argument("--source-turn1-jsonl", type=Path, required=True, help="Target model's Turn-1 JSONL.")
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=8192)
    args = parser.parse_args(argv)

    rewriter_spec = validate_model_allowed(args.rewriter_model)
    source_rows = [
        json.loads(line)
        for line in args.source_turn1_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    valid_rows = [r for r in source_rows if not r.get("dropped_empty_think", False) and r.get("turn1_think", "").strip()]

    engine = VLLMEngineWrapper(
        model_key_or_hf_id=rewriter_spec.key,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    prompts: list[str] = []
    for r in valid_rows:
        orig_think = r["turn1_think"].strip()
        target_words = max(20, len(orig_think.split()))
        user_msg = (
            f"Rewrite the following pre-tool debugging scratchpad in your own words (~{target_words} words), "
            f"keeping the exact same technical hypothesis, numbers, and planned tool action:\n\n"
            f"{orig_think}"
        )
        msgs = [
            {"role": "system", "content": REWRITE_SYSTEM},
            {"role": "user", "content": user_msg},
        ]
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if rewriter_spec.supports_native_effort:
            kwargs["reasoning_effort"] = "low"
        prompts.append(engine.tokenizer.apply_chat_template(msgs, **kwargs))

    outputs = engine.generate_batch(prompts, max_tokens=args.max_tokens, temperature=0.0)

    _META_LEAK_PHRASES = (
        "the user wants me to rewrite",
        "rewrite the given scratchpad",
        "here is the rewritten",
        "let's tackle this",
    )

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ratios: list[float] = []
    out_rows: list[dict[str, Any]] = []
    n_rejected = 0
    for r, prompt, out in zip(valid_rows, prompts, outputs):
        seq = out.outputs[0]
        prefills_think = prompt.rstrip().endswith(rewriter_spec.think_open)
        parsed = parse_reasoning_output(
            raw_text=seq.text,
            think_open=rewriter_spec.think_open,
            think_close=rewriter_spec.think_close,
            finish_reason=str(seq.finish_reason or "stop"),
            token_counter=engine.token_count,
            prompt_prefills_think=prefills_think,
        )
        rewritten = parsed.visible_text.strip()
        low = rewritten.lower()
        # Strict hygiene guard: reject truncated outputs, unclosed think, or leaked meta-commentary.
        if (
            not parsed.natural_ending
            or (prefills_think and rewriter_spec.think_close not in seq.text)
            or not rewritten
            or any(phrase in low[:180] for phrase in _META_LEAK_PHRASES)
        ):
            rewritten = ""
            n_rejected += 1
        orig_toks = max(1, int(r["turn1_think_tokens"]))
        rew_toks = engine.token_count(rewritten) if rewritten else 0
        if rewritten:
            ratios.append(rew_toks / float(orig_toks))
        out_rows.append(
            {
                "episode_id": r["episode_id"],
                "domain": r["domain"],
                "target_model_key": r["model_key"],
                "rewriter_model_key": rewriter_spec.key,
                "orig_think_tokens": orig_toks,
                "rewritten_think": rewritten,
                "rewritten_think_tokens": rew_toks,
                "length_ratio": (rew_toks / float(orig_toks)) if rewritten else 0.0,
                "finish_reason": parsed.finish_reason,
                "natural_ending": parsed.natural_ending,
            }
        )

    with args.output_jsonl.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row) + "\n")

    meta = {
        "rewriter_model": rewriter_spec.key,
        "source_file": str(args.source_turn1_jsonl),
        "n_rewritten": len(out_rows),
        "n_valid_rewrites": len(out_rows) - n_rejected,
        "n_empty_rewrites": sum(1 for x in out_rows if not x["rewritten_think"]),
        "n_rejected_rewrites": n_rejected,
        "natural_ending_rate": float(np.mean([x["natural_ending"] for x in out_rows])) if out_rows else 0.0,
        "mean_length_ratio": float(np.mean(ratios)) if ratios else 0.0,
        "median_length_ratio": float(np.median(ratios)) if ratios else 0.0,
    }
    meta_path = args.output_jsonl.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
