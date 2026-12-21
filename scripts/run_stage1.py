#!/usr/bin/env python3
"""CLI entrypoint for Stage-1 Controlled Multi-Turn Belief-Revision Benchmark."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from itlock.benchmark import DEFAULT_PER_DOMAIN, DEFAULT_SEED, benchmark_fingerprint, build_stage1_benchmark
from itlock.eval import (
    DeterministicMockBackend,
    evaluate_stage1_gate,
    run_stage1_for_model,
)
from itlock.models import validate_model_allowed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage-1 Interleaved-Thinking Paradox suite.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["olmo-3-7b-think"],
        help="Allowlisted model keys or HF IDs (Qwen strictly banned).",
    )
    parser.add_argument("--backend", choices=["mock", "hf"], default="mock")
    parser.add_argument("--per-domain", type=int, default=DEFAULT_PER_DOMAIN)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sunk-tier", choices=["short", "medium", "extended"], default="medium")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage1"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Validate all models upfront before touching GPU or benchmark.
    specs = [validate_model_allowed(m) for m in args.models]
    episodes = build_stage1_benchmark(per_domain=args.per_domain, seed=args.seed)
    fp = benchmark_fingerprint(episodes)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []

    for spec in specs:
        if args.backend == "mock":
            backend = DeterministicMockBackend(seed=args.seed)
            require_gpu = False
        else:
            from itlock.eval.hf_backend import HuggingFaceBackend

            backend = HuggingFaceBackend(model_key_or_hf_id=spec.key)
            require_gpu = True

        out_jsonl = args.output_dir / f"{spec.key}_{args.sunk_tier}.jsonl"
        if out_jsonl.exists():
            out_jsonl.unlink()

        _, summary = run_stage1_for_model(
            episodes=episodes,
            model_key_or_hf_id=spec.key,
            backend=backend,
            sunk_tier=args.sunk_tier,
            require_gpu_check=require_gpu,
            output_jsonl=out_jsonl,
        )
        summaries.append(summary)

    verdict = evaluate_stage1_gate(summaries)
    report = {
        "benchmark_fingerprint": fp,
        "num_pairs": len(episodes),
        "backend": args.backend,
        "sunk_tier": args.sunk_tier,
        "summaries": [asdict(s) for s in summaries],
        "gate_verdict": asdict(verdict),
    }
    report_path = args.output_dir / "stage1_summary.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"decision": verdict.decision, "report": str(report_path), "fingerprint": fp}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
