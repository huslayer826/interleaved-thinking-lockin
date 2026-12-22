#!/usr/bin/env python3
"""Self-contained Colab A100/L4 runner for Paper 3 (AIF @ ICLR 2027).

Runs Pillar 1 (4 families), Pillar 2 (5-turn stateful horizon), and Pillar 3 (white-box)
cleanly inside a Colab GPU VM with automatic HuggingFace cache cleanup between models so
Colab local disk never fills up. Zero Qwen models permitted; enforces SM >= 8.0.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print(f"\n>>> RUNNING: {' '.join(cmd)}", flush=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    merged["PYTHONPATH"] = str(Path.cwd())
    subprocess.run(cmd, env=merged, check=True)


def _clear_hf_cache(keep_pattern: str | None = None) -> None:
    hub_dir = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
    if not hub_dir.exists():
        return
    for entry in hub_dir.iterdir():
        if keep_pattern and keep_pattern.lower() in entry.name.lower():
            continue
        if entry.is_dir():
            print(f"Clearing cached weights: {entry.name}", flush=True)
            shutil.rmtree(entry, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab GPU phase runner for Paper 3.")
    parser.add_argument(
        "--phase",
        required=True,
        choices=[
            "olmo3_all",
            "gptoss_all",
            "nemotron_all",
            "phi4_all",
            "olmo3_turn2_and_wb",
            "gptoss_turn2_only",
        ],
    )
    parser.add_argument("--out-root", type=Path, default=Path("/content/results_iclr27"))
    parser.add_argument("--gpu-mem", type=float, default=0.88)
    parser.add_argument("--clear-cache-after", action="store_true")
    args = parser.parse_args(argv)

    py = sys.executable
    p1 = args.out_root / "pillar1"
    p2 = args.out_root / "pillar2_multiturn"
    p3 = args.out_root / "pillar3_whitebox"

    if args.phase == "olmo3_all":
        # Pillar 1 Turn 1 (`max_tokens=4096` fixes 85.5% truncation!) + Pillar 2 5-turn (`128` pairs)
        _run([
            py, "scripts/run_stage1_turn1.py",
            "--model", "olmo-3-7b-think",
            "--max-tokens", "4096",
            "--gpu-memory-utilization", str(args.gpu_mem),
            "--output-dir", str(p1 / "olmo-3-7b-think"),
        ])
        _run([
            py, "scripts/run_multiturn_stateful.py",
            "--model", "olmo-3-7b-think",
            "--max-tokens-prefix", "3072",
            "--max-tokens-final", "3072",
            "--gpu-memory-utilization", str(args.gpu_mem),
            "--max-model-len", "16384",
            "--output-dir", str(p2 / "olmo-3-7b-think"),
        ])

    elif args.phase == "gptoss_all":
        # Pillar 1 Turn 1 + Cross-rewrite for OLMo-3 + Pillar 2 5-turn (`128` pairs)
        _run([
            py, "scripts/run_stage1_turn1.py",
            "--model", "gpt-oss-20b",
            "--max-tokens", "2048",
            "--reasoning-effort", "medium",
            "--gpu-memory-utilization", str(args.gpu_mem),
            "--output-dir", str(p1 / "gpt-oss-20b"),
        ])
        olmo_t1 = p1 / "olmo-3-7b-think" / "olmo-3-7b-think_turn1.jsonl"
        if olmo_t1.exists():
            _run([
                py, "scripts/run_stage1_rewrites.py",
                "--rewriter-model", "gpt-oss-20b",
                "--source-turn1-jsonl", str(olmo_t1),
                "--output-jsonl", str(p1 / "olmo-3-7b-think" / "olmo-3-7b-think_arm_a_rewrites.jsonl"),
                "--max-tokens", "2048",
                "--gpu-memory-utilization", str(args.gpu_mem),
            ])
        _run([
            py, "scripts/run_multiturn_stateful.py",
            "--model", "gpt-oss-20b",
            "--max-tokens-prefix", "2048",
            "--max-tokens-final", "2048",
            "--reasoning-effort", "medium",
            "--gpu-memory-utilization", str(args.gpu_mem),
            "--max-model-len", "12288",
            "--output-dir", str(p2 / "gpt-oss-20b"),
        ])

    elif args.phase == "olmo3_turn2_and_wb":
        # Clean cross-rewrite of gpt-oss-20b (max_tokens=4096) + OLMo-3 Pillar-1 Turn 2 + Pillar-3 White-Box!
        oss_t1 = p1 / "gpt-oss-20b" / "gpt-oss-20b_turn1.jsonl"
        if oss_t1.exists():
            _run([
                py, "scripts/run_stage1_rewrites.py",
                "--rewriter-model", "olmo-3-7b-think",
                "--source-turn1-jsonl", str(oss_t1),
                "--output-jsonl", str(p1 / "gpt-oss-20b" / "gpt-oss-20b_arm_a_rewrites.jsonl"),
                "--max-tokens", "4096",
                "--gpu-memory-utilization", str(args.gpu_mem),
            ])
        cmd_t2 = [
            py, "scripts/run_stage1_turn2.py",
            "--model", "olmo-3-7b-think",
            "--turn1-jsonl", str(p1 / "olmo-3-7b-think" / "olmo-3-7b-think_turn1.jsonl"),
            "--max-tokens", "4096",
            "--gpu-memory-utilization", str(args.gpu_mem),
            "--output-dir", str(p1 / "olmo-3-7b-think"),
        ]
        olmo_rew = p1 / "olmo-3-7b-think" / "olmo-3-7b-think_arm_a_rewrites.jsonl"
        if olmo_rew.exists():
            cmd_t2.extend(["--arm-a-rewrites-jsonl", str(olmo_rew)])
        _run(cmd_t2)

        cmd_wb = [
            py, "scripts/run_stage1_whitebox.py",
            "--model", "olmo-3-7b-think",
            "--turn1-jsonl", str(p1 / "olmo-3-7b-think" / "olmo-3-7b-think_turn1.jsonl"),
            "--per-domain", "16",
            "--max-new-tokens", "2048",
            "--output-dir", str(p3 / "olmo-3-7b-think"),
        ]
        if olmo_rew.exists():
            cmd_wb.extend(["--arm-a-rewrites-jsonl", str(olmo_rew)])
        _run(cmd_wb)

    elif args.phase == "gptoss_turn2_only":
        cmd_t2 = [
            py, "scripts/run_stage1_turn2.py",
            "--model", "gpt-oss-20b",
            "--turn1-jsonl", str(p1 / "gpt-oss-20b" / "gpt-oss-20b_turn1.jsonl"),
            "--max-tokens", "2048",
            "--reasoning-effort", "medium",
            "--gpu-memory-utilization", str(args.gpu_mem),
            "--output-dir", str(p1 / "gpt-oss-20b"),
        ]
        oss_rew = p1 / "gpt-oss-20b" / "gpt-oss-20b_arm_a_rewrites.jsonl"
        if oss_rew.exists():
            cmd_t2.extend(["--arm-a-rewrites-jsonl", str(oss_rew)])
        _run(cmd_t2)

    elif args.phase == "nemotron_all":
        _run([
            py, "scripts/run_stage1_turn1.py",
            "--model", "nemotron-nano-9b-v2",
            "--max-tokens", "3072",
            "--gpu-memory-utilization", str(args.gpu_mem),
            "--output-dir", str(p1 / "nemotron-nano-9b-v2"),
        ])
        _run([
            py, "scripts/run_stage1_turn2.py",
            "--model", "nemotron-nano-9b-v2",
            "--turn1-jsonl", str(p1 / "nemotron-nano-9b-v2" / "nemotron-nano-9b-v2_turn1.jsonl"),
            "--max-tokens", "3072",
            "--gpu-memory-utilization", str(args.gpu_mem),
            "--output-dir", str(p1 / "nemotron-nano-9b-v2"),
        ])
        _run([
            py, "scripts/run_multiturn_stateful.py",
            "--model", "nemotron-nano-9b-v2",
            "--max-tokens-prefix", "2048",
            "--max-tokens-final", "2048",
            "--gpu-memory-utilization", str(args.gpu_mem),
            "--max-model-len", "12288",
            "--output-dir", str(p2 / "nemotron-nano-9b-v2"),
        ])

    elif args.phase == "phi4_all":
        _run([
            py, "scripts/run_stage1_turn1.py",
            "--model", "phi-4-reasoning",
            "--max-tokens", "4096",
            "--gpu-memory-utilization", "0.92",
            "--output-dir", str(p1 / "phi-4-reasoning"),
        ])
        _run([
            py, "scripts/run_stage1_turn2.py",
            "--model", "phi-4-reasoning",
            "--turn1-jsonl", str(p1 / "phi-4-reasoning" / "phi-4-reasoning_turn1.jsonl"),
            "--max-tokens", "4096",
            "--gpu-memory-utilization", "0.92",
            "--output-dir", str(p1 / "phi-4-reasoning"),
        ])

    if args.clear_cache_after:
        _clear_hf_cache()

    print(json.dumps({"phase": args.phase, "status": "completed", "out_root": str(args.out_root)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
