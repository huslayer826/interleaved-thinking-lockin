#!/usr/bin/env python3
"""Offline CLI replaying real Stage-1 test trajectories through the E7 radix prefix-cache Pareto simulator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from itlock.stage2.e7_systems_sim import replay_stage1_episodes_for_pareto


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    res = replay_stage1_episodes_for_pareto(a.episodes, a.model, block_size=a.block_size)
    print(json.dumps(res, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
