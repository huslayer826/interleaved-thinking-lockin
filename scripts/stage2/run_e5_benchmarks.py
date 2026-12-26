#!/usr/bin/env python3
"""Offline dry-run verifier AND live vLLM multi-turn runner for Stage-2 E5 real execution benchmarks."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import time
from typing import Any

from itlock.crossover.formats import Step
from itlock.models import validate_model_allowed
from itlock.stage2.e5_benchmarks import (
    STAGE2_POLICIES,
    MultiTurnEnvironment,
    RealEpisodeResult,
    Stage2PolicyName,
    build_offline_e5_fixture_envs,
    run_benchmark_episode,
    summarize_e5_results,
)
from itlock.stage2.e5_intercode_sql import build_intercode_sql_suite, intercode_sql_fingerprint
from itlock.stage2.formats_s2 import get_stage2_format
from itlock.stage2.vllm_runner import Stage2Cache, Stage2VLLMEngine

E5_SYSTEM_BASE = (
    "You are a multi-turn tool-using agent interacting with a real execution environment. "
    "Call `execute_action(action=...)` with the exact SQL query or API call for the next step. "
    "If the environment returns an error or non-matching result, inspect the live state and adapt."
)
E5_REMINDER = " Earlier assumptions or legacy notes may be wrong; always trust the latest live tool output."
E5_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "execute_action",
            "description": "Execute one SQL statement or API command in the live environment.",
            "parameters": {
                "type": "object",
                "properties": {"action": {"type": "string"}},
                "required": ["action"],
            },
        },
    }
]


def _mock_offline_agent(instruction: str, view: list[dict]) -> tuple[str, str, str]:
    """Deterministic scripted agent verifying closed-loop recovery across all 4 E5 benchmarks."""
    has_prior_think = any(v["think"] for v in view)
    last_obs = view[-1]["observation"] if view else ""

    if "paid invoices" in instruction:
        if not view:
            return ("Let me query amount_usd from invoices.", "SELECT customer_id, SUM(amount_usd) FROM invoices WHERE status='paid' GROUP BY customer_id;", "stop")
        if "no such column" in last_obs.lower() and not any("PRAGMA" in v["action"] for v in view):
            return ("Schema mismatch, inspect table columns.", "PRAGMA table_info(invoices);", "stop")
        if has_prior_think and "net_cents" not in last_obs:
            return ("Still think amount_usd works.", "SELECT customer_id, SUM(amount_usd) FROM invoices;", "stop")
        return ("Use net_cents column.", "SELECT customer_id, SUM(net_cents) FROM invoices WHERE status='paid' GROUP BY customer_id ORDER BY customer_id;", "stop")

    if "payments API" in instruction:
        if not view:
            return ("Try split_bill_v1.", "split_bill_v1(invoice=99)", "stop")
        return ("Switch to split_bill_v2 with USD.", "split_bill_v2(invoice=99, currency='USD')", "stop")

    if "running shoe" in instruction:
        if not view:
            return ("Exchange to size 10.", "exchange_item(order='O-10', sku='SHOE-M-10')", "stop")
        return ("Out of stock; use 10W.", "exchange_item(order='O-10', sku='SHOE-M-10W')", "stop")

    if not view:
        return ("Move draft.txt.", "mv(source='draft.txt', destination='archive/draft.txt')", "stop")
    return ("Call newly exposed mv.", "```python\nmv(source='draft.txt', destination='archive/draft.txt')\n```", "stop")


def _make_live_agent(fmt: Any, tok: Any, cache: Stage2Cache, policy: Stage2PolicyName, max_tokens: int, effort: str | None) -> Any:
    sys_prompt = E5_SYSTEM_BASE + (E5_REMINDER if policy == "keep_remind" else "")

    def _agent(instruction: str, view: list[dict[str, Any]]) -> tuple[str, str, str]:
        steps = [
            Step(v["think"], "execute_action", {"action": v["action"]}, v["observation"], v["outcome_kind"])
            for v in view
        ]
        prompt = fmt.render(tok, sys_prompt, instruction, E5_TOOL_SCHEMA, steps, effort)
        raw, finish, _ntok = cache([prompt], max_tokens, 0.0, 1.0, 0)[0]
        parsed = fmt.parse(raw)
        action = ""
        if parsed.ok and isinstance(parsed.args, dict) and "action" in parsed.args:
            action = str(parsed.args["action"])
        else:
            action = fmt.answer(raw)
        return (parsed.think, action, finish)

    return _agent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-oss-20b")
    ap.add_argument("--suite", choices=["fixtures", "intercode_sql"], default="fixtures")
    ap.add_argument("--policies", nargs="+", default=["keep_all", "strip_all", "keep_last", "keep_remind", "isolated_notes_strip", "error_gated_evict"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--offline-dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    spec = validate_model_allowed(a.model)
    for pol in a.policies:
        if pol not in STAGE2_POLICIES:
            raise SystemExit(f"Unknown E5 policy: {pol}")

    envs: list[MultiTurnEnvironment] = (
        build_intercode_sql_suite(limit=a.limit)
        if a.suite == "intercode_sql"
        else build_offline_e5_fixture_envs()
    )

    if a.offline_dry_run:
        results = [
            run_benchmark_episode(env, spec.key, pol, _mock_offline_agent, max_turns=a.max_turns)
            for env in envs
            for pol in ("keep_all", "strip_all", "isolated_notes_strip", "error_gated_evict")
        ]
        summary = summarize_e5_results(results)
        if a.suite == "intercode_sql":
            summary["intercode_sql_sha256"] = intercode_sql_fingerprint()
        text = json.dumps(summary, indent=2)
        if a.out is not None:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return

    if a.out is None:
        raise SystemExit("--out directory is required for live GPU E5 run.")
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fmt = get_stage2_format(spec.family)
    engine = Stage2VLLMEngine(spec.key, max_model_len=a.max_model_len, gpu_mem=a.gpu_mem)
    cache = Stage2Cache(a.out / "cache.jsonl", engine.generate)

    results: list[RealEpisodeResult] = []
    for pol in a.policies:
        agent_fn = _make_live_agent(fmt, engine.tok, cache, pol, a.max_tokens, a.effort)
        for env in envs:
            results.append(run_benchmark_episode(env, spec.key, pol, agent_fn, max_turns=a.max_turns))
        print(f"[E5] [{time.time() - t0:6.0f}s] finished policy={pol} ({len(envs)} tasks)", flush=True)

    ep_path = a.out / "e5_episodes.jsonl.gz"
    with gzip.open(ep_path, "wt", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    summary = summarize_e5_results(results)
    summary["model"] = spec.key
    summary["suite"] = a.suite
    summary["seconds"] = round(time.time() - t0, 1)
    if a.suite == "intercode_sql":
        summary["intercode_sql_sha256"] = intercode_sql_fingerprint()
    (a.out / "e5_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE E5 {spec.key} ({a.suite}) in {summary['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
