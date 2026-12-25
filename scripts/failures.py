#!/usr/bin/env python3
"""Print the transcript of one failed episode per policy, context and outcome.

    failures.py <run-dir> [max-episodes] [chars]
"""
from pathlib import Path
import sys

from itlock.crossover.analysis import load

run, top, chars = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 6, int(sys.argv[3]) if len(sys.argv) > 3 else 260
seen = set()
for r in load(run / "episodes.jsonl.gz"):
    k = (r["policy"], r["results"], r["status"], r["locked_in"])
    if r["success"] or k in seen or len(seen) >= top:
        continue
    seen.add(k)
    print(f"\n##### {r['policy']} results={r['results']} {r['item_id']} {r['evidence']} -> {r['status']} target={r['target_correct']} memory={r['memory_ok']} locked={r['locked_in']}")
    for x in r["log"]:
        tail = f" ... {x['think'][-140:]!r}" if x["finish"] != "stop" else ""
        print(f"[{x['turn']}] {x['tokens']} {x['finish']} {x['think'][:chars]!r}{tail}\n   -> {x['tool']} {str(x['args'])[:220]}")
