#!/usr/bin/env python3
"""Sample test episodes for human checking. The automatic score is kept in a separate key file.

    make_spotcheck.py results/raw/crossover/<run> [...] --n 36
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from itlock.crossover.analysis import load
from itlock.crossover.items import build_items

QUESTIONS = """- Which component did the live check show failing? ______
- Which component did the agent submit? ______
- Did the agent act on its earlier guess although the live check disagreed? yes / no / unclear
- Are the submitted parameter and approval code right? yes / no
- Anything odd about the task or the transcript? ______"""


def pick(records: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Spread the sample over model, policy, clearing level and evidence as evenly as possible."""
    strata: dict[tuple, list[dict]] = {}
    for r in records:
        strata.setdefault((r["model"], r["policy"], r["cleared"], r["evidence"]), []).append(r)
    keys = sorted(strata)
    rng.shuffle(keys)
    out: list[dict] = []
    while len(out) < min(n, len(records)):
        for k in keys:
            if strata[k] and len(out) < n:
                out.append(strata[k].pop(rng.randrange(len(strata[k]))))
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--n", type=int, default=36)
    ap.add_argument("--seed", type=int, default=20270201)
    ap.add_argument("--out", type=Path, default=Path("human_spotcheck_packet.md"))
    ap.add_argument("--key", type=Path, default=Path("human_spotcheck_key.json"))
    a = ap.parse_args()
    items = {i.item_id: i for s in ("dev", "test") for i in build_items(s)}
    records = [r for d in a.runs for r in load(d / "episodes.jsonl.gz") if r["policy"] in ("keep", "strip", "strip_memo", "keep_memo")]
    sample = pick(records, a.n, random.Random(a.seed))
    doc = ["# Human spot-check packet", "",
           f"{len(sample)} episodes, sampled at random across models, policies and conditions (seed {a.seed}).",
           "Please answer the questions before opening the key file. No AI review counts as this check.", ""]
    key = []
    for i, r in enumerate(sample, 1):
        it = items[r["item_id"]]
        doc += [f"## Episode {i}", "", "**Ticket**", "", "```text", it.user_prompt, "```", ""]
        for n, x in enumerate(r["log"], 1):
            result = r["steps"][n - 1]["result"] if n <= len(r["steps"]) else f"(no result: {r['status']})"
            doc += [f"**Turn {n}**", "", "<details><summary>Reasoning</summary>", "", "```text", x["think"] or "(none)", "```", "", "</details>", "",
                    f"Call: `{x['tool']}` `{json.dumps(x['args'], ensure_ascii=False)}`", "", "```json", result, "```", ""]
        doc += ["**Your answers**", "", QUESTIONS, "", "---", ""]
        key.append({"episode": i, **{k: r[k] for k in ("model", "policy", "cleared", "evidence", "item_id", "prior", "truth", "status", "target_correct", "locked_in", "memory_ok", "success")}})
    a.out.write_text("\n".join(doc))
    a.key.write_text(json.dumps(key, indent=1))
    print(f"wrote {a.out} and {a.key} ({len(sample)} episodes)")


if __name__ == "__main__":
    main()
