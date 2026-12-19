"""Deprecated single-shot Stage-1 script; use staged Phase 1-4 scripts (`run_stage1_turn1.py`, `run_stage1_rewrites.py`, `run_stage1_turn2.py`, `run_stage1_whitebox.py`)."""

from __future__ import annotations

import sys


def main() -> int:
    print(
        "Deprecated: use staged per-family scripts run_stage1_turn1.py -> "
        "run_stage1_rewrites.py -> run_stage1_turn2.py -> run_stage1_whitebox.py.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
