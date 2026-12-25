#!/usr/bin/env python3
"""Render crossover prompts with a model's real tokenizer and check what each policy exposes."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

from itlock.crossover.env import NOTE_SYSTEM, REMOVED, RESULTS, execute, tool_schemas
from itlock.crossover.formats import FORMATS, Step
from itlock.crossover.items import build_items
from itlock.crossover.rollout import POLICIES, Episode
from itlock.models import validate_model_allowed

# The exact markup that wraps one kept reasoning block in each family.
BLOCK = {
    "gpt_oss": re.compile(r"<\|start\|>assistant<\|channel\|>analysis<\|message\|>THOUGHT\d<\|end\|>"),
    "olmo3": re.compile(r"<think>THOUGHT\d</think>"),
    "nemotron": re.compile(r"<think>\nTHOUGHT\d\n</think>\n\n"),
    "phi4": re.compile(r"<think>\nTHOUGHT\d\n</think>\n"),
    "r1_llama": re.compile(r"<think>\nTHOUGHT\d\n</think>\n"),
}


def main() -> None:
    spec = validate_model_allowed(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(spec.hf_id, trust_remote_code=False)
    fmt = FORMATS[spec.family]
    it = build_items("dev")[0]
    s = it.spec
    calls = [("open_incident", {"ticket_id": it.ticket_id}), ("query_telemetry", {"window_id": it.window_id}), ("get_change_policy", {"tier": it.tier}), (s.live_tool, {s.live_arg: it.live_id})]
    steps = [Step(f"THOUGHT{i}", t, a, execute(it, "x", "y", t, a).text, t, f"NOTE{i}") for i, (t, a) in enumerate(calls)]
    out = {}
    for pol in ("keep", "strip", "last1"):
        for fate in RESULTS:
            e = Episode(it, "x", "y", POLICIES[pol], fate, steps=steps)
            p = out[(pol, fate)] = fmt.render(tok, e.system(), it.user_prompt, tool_schemas(it), e.view(), "medium")
            want = {"keep": [0, 1, 2, 3], "strip": [], "last1": [3]}[pol]
            assert [i for i in range(4) if f"THOUGHT{i}" in p] == want, (pol, fate)
            assert p.count(REMOVED) == (3 if fate == "removed" else 0)
            assert [i for i in range(4) if f"NOTE{i}" in p] == ([0, 1, 2] if fate == "notes" else [])
            assert it.token in p and (it.approval_code in p) == (fate == "visible")
    ids = {k: len(tok.encode(v, add_special_tokens=False)) for k, v in out.items()}
    # Stripping must remove the reasoning and nothing else.
    a = out[("keep", "visible")]
    for fate in RESULTS:
        bare = BLOCK[spec.family].sub("", out[("keep", fate)])
        assert bare == out[("strip", fate)], "stripped prompt differs by more than the reasoning blocks"
    note = fmt.render(tok, NOTE_SYSTEM, "REQUEST", [], [], "medium")
    assert "REQUEST" in note and "open_incident" not in note
    print(spec.key, "ok", {"+".join(k): v for k, v in ids.items()})
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(a)


if __name__ == "__main__":
    main()
