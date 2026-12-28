#!/usr/bin/env python3
"""Offline CLI runner for E3.4 domain-heterogeneity commitment audit and E3 dry-run checks.

Zero GPU required for `--mode audit-domain`: directly analyzes existing Stage-1 test `.jsonl.gz`
transcripts to quantify pre-live-check verbal commitment, Turn-3 (`last1`) carryover, and
commitment-stratified lock-in across all 4 domains.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from itlock.crossover.items import build_items
from itlock.stage2.e3_confounds import audit_domain_commitment_from_episodes, build_cue_swap_items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["audit-domain", "cue-swap-fingerprint"], default="audit-domain")
    ap.add_argument("--episodes", type=Path, nargs="+", help="Path(s) to episodes.jsonl.gz files.")
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--policy", default="keep")
    ap.add_argument("--results-fate", default="visible")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    items = build_items(a.split)
    items_by_id = {it.item_id: it for it in items}

    if a.mode == "cue-swap-fingerprint":
        perturbed, fp = build_cue_swap_items(items)
        payload = {"split": a.split, "n_perturbed_items": len(perturbed), "sha256": fp}
        print(json.dumps(payload, indent=2))
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(payload, indent=2) + "\n")
        return

    if not a.episodes:
        raise SystemExit("--episodes is required for --mode audit-domain")

    report = {}
    for ep_path in a.episodes:
        key = ep_path.parent.name
        report[key] = audit_domain_commitment_from_episodes(
            ep_path,
            items_by_id=items_by_id,
            results_fate=a.results_fate,
            policy=a.policy,
        )
    print(json.dumps(report, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
