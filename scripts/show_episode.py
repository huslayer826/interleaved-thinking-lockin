#!/usr/bin/env python3
"""Print readable transcripts. Example: show_episode.py <raw-dir> --policy keep --evidence conflict --only locked_in -n 2"""

from __future__ import annotations

import argparse
from pathlib import Path

from itlock.crossover.analysis import load

ap = argparse.ArgumentParser()
ap.add_argument("raw", type=Path)
ap.add_argument("--file", default="episodes")
ap.add_argument("--policy")
ap.add_argument("--evidence")
ap.add_argument("--results", choices=["visible", "removed", "notes"])
ap.add_argument("--only", help="record field that must be true, or a status")
ap.add_argument("--fail", action="store_true")
ap.add_argument("-n", type=int, default=1)
ap.add_argument("--chars", type=int, default=700)
a = ap.parse_args()
k = 0
for r in load(a.raw / f"{a.file}.jsonl.gz"):
    if (a.policy and r["policy"] != a.policy) or (a.evidence and r["evidence"] != a.evidence):
        continue
    if a.results and r["results"] != a.results:
        continue
    if a.fail and r["success"]:
        continue
    if a.only and not (r.get(a.only) is True or r["status"] == a.only):
        continue
    print(f"\n##### {r['item_id']} prior={r['prior']} truth={r['truth']} {r['evidence']} {r['policy']} results={r['results']} -> {r['status']} success={r['success']} target={r['target_correct']} memory={r['memory_ok']}")
    for x in r["log"]:
        print(f"[{x['turn']}] ({x['tokens']} tok, {x['finish']}) THINK {x['think'][:a.chars]!r}\n    CALL {x['tool']} {x['args']}")
        if not x["tool"]:
            print("    RAW", repr(x["raw"][-400:]))
    k += 1
    if k >= a.n:
        break
