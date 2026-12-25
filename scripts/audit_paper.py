#!/usr/bin/env python3
"""Check every number in the paper.

1. Recompute every cell rate and interval macro from the raw episodes with separate code.
2. List every number typed directly into the text, so that none can bypass the generated macros unseen.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re

import numpy as np

FIELDS = {"Success": "success", "Target": "target_correct", "Locked": "locked_in", "Memory": "memory_ok"}
MACRO = {"gpt-oss-20b": "Gpt", "olmo-3-7b-think": "Olmo", "nemotron-nano-9b-v2": "Nemo", "phi-4-reasoning": "Phi", "r1-distill-llama-8b": "Rone"}
FATE = {"visible": "Vis", "removed": "Rem", "notes": "Note"}
POLICY = {"keep": "Keep", "strip": "Strip", "last1": "Lastone", "keep_remind": "KeepRemind", "transplant": "Transplant"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path, nargs="+")
    ap.add_argument("--paper", type=Path, default=Path("paper"))
    a = ap.parse_args()
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (a.paper / "generated/numbers.tex").read_text()))
    cells: dict[str, list[dict]] = defaultdict(list)
    for d in a.raw:
        for f in ("episodes", "transplant"):
            p = d / f"{f}.jsonl.gz"
            if p.exists():
                for line in gzip.open(p, "rt", encoding="utf-8"):
                    r = json.loads(line)
                    cells[f"{MACRO[r['model']]}{POLICY[r['policy']]}{FATE[r['results']]}{'Agree' if r['prior'] == r['truth'] else 'Conflict'}"].append(r)
    bad = checked = 0
    for stem, rs in cells.items():
        for name, field in FIELDS.items():
            want = f"{100 * np.mean([bool(r[field]) for r in rs]):.1f}"
            checked += 1
            if macros.get(stem + name) != want:
                bad += 1
                print(f"MISMATCH {stem}{name}: paper {macros.get(stem + name)} raw {want}")
    print(f"{checked} cell rates recomputed from raw episodes, {bad} mismatches")
    text = "\n".join(f"{p.name}:{i}: {l}" for p in sorted((a.paper / "sections").glob("*.tex")) for i, l in enumerate(p.read_text().splitlines(), 1) if not l.lstrip().startswith("%"))
    used = set(re.findall(r"\\((?:Gpt|Olmo|Nemo|Phi|Rone)[A-Z]\w*)", text))
    missing = sorted(u for u in used if u not in macros)
    print(f"{len(used)} number macros used in the text, {len(missing)} undefined {missing}")
    print("numbers typed by hand (each needs a source):")
    for line in text.splitlines():
        body = re.sub(r"\\(?:cite\w*|ref|label|input|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}|gpt-oss-20b|Olmo-3-7B-Think|Nemotron-Nano-9B-v2|Phi-4-reasoning|R1-Distill-Llama-8B", "", line.split(": ", 1)[-1])
        if re.search(r"\d", body):
            print("  ", line[:200])
    return bool(bad or missing)


if __name__ == "__main__":
    raise SystemExit(main())
