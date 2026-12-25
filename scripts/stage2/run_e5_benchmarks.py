#!/usr/bin/env python3
"""Offline dry-run verifier and GPU-ready CLI for Stage-2 E5 real multi-turn benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from itlock.models import validate_model_allowed
from itlock.stage2.e5_benchmarks import (
    STAGE2_POLICIES,
    build_offline_e5_fixture_envs,
    run_benchmark_episode,
    summarize_e5_results,
)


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-oss-20b")
    ap.add_argument("--offline-dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    validate_model_allowed(a.model)
    if not a.offline_dry_run:
        raise SystemExit(
            "GPU E5 execution is held during Stage-2 offline engineering; pass --offline-dry-run."
        )

    envs = build_offline_e5_fixture_envs()
    results = []
    for env in envs:
        for pol in ("keep_all", "strip_all", "isolated_notes_strip", "error_gated_evict"):
            assert pol in STAGE2_POLICIES
            results.append(run_benchmark_episode(env, a.model, pol, _mock_offline_agent))

    text = json.dumps(summarize_e5_results(results), indent=2)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
