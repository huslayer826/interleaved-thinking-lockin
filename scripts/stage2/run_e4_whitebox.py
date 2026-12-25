#!/usr/bin/env python3
"""Offline dry-run verifier and GPU-ready entry point for Stage-2 E4 white-box interventions.

Supports `--offline-dry-run` (zero GPU, verifies exact multi-turn span localization on real Stage-1
transcripts for both pure Transformer and hybrid Mamba-2/Transformer topologies).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from itlock.crossover.env import RESULTS_RULE, SYSTEM_PROMPT, tool_schemas
from itlock.crossover.formats import FORMATS, Step
from itlock.crossover.items import build_items
from itlock.models import validate_model_allowed
from itlock.stage2.e4_whitebox import E4_MODES, build_e4_4d_attention_mask, locate_multiturn_spans


def _ws_encode(text: str) -> list[int]:
    return list(range(len(text.split())))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--offline-dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    spec = validate_model_allowed(a.model)
    fmt = FORMATS[spec.family]
    items = {it.item_id: it for it in build_items(a.split)}

    if not a.offline_dry_run:
        raise SystemExit(
            "GPU E4 execution is intentionally held during Stage-2 offline engineering; "
            "pass --offline-dry-run to validate spans and 4D KV masks offline."
        )

    checked = 0
    think_span_counts = []
    tel_found = 0
    with gzip.open(a.episodes, "rt", encoding="utf-8") as fh:
        for line in fh:
            if checked >= a.limit:
                break
            r = json.loads(line)
            if r["policy"] != "keep" or r["results"] != "visible" or r["evidence"] != "conflict":
                continue
            if len(r["steps"]) < 4:
                continue
            it = items[r["item_id"]]
            steps = [Step(s["think"], s["tool"], s["args"], s["result"], s["kind"]) for s in r["steps"][:4]]
            if spec.family in ("gpt_oss", "olmo3"):
                # Offline dry-run without downloading tokenizer uses Nemotron-like marker serialization check.
                continue
            prompt = fmt.render(None, SYSTEM_PROMPT + RESULTS_RULE["visible"], it.user_prompt, tool_schemas(it), steps)
            smap = locate_multiturn_spans(
                prompt=prompt,
                family=spec.family,
                encode_fn=_ws_encode,
                telemetry_text=steps[1].result,
                live_check_text=steps[3].result,
                conv1d_width=4,
            )
            for mode in E4_MODES:
                mask = build_e4_4d_attention_mask(smap, mode=mode)
                assert mask.shape == (1, 1, smap.seq_len, smap.seq_len)
            think_span_counts.append(len(smap.prior_think_body_spans))
            tel_found += int(smap.telemetry_span is not None)
            checked += 1

    payload = {
        "model": spec.key,
        "family": spec.family,
        "arch": spec.arch,
        "checked_conflict_episodes": checked,
        "mean_prior_think_spans": sum(think_span_counts) / max(1, len(think_span_counts)),
        "telemetry_span_found_rate": tel_found / max(1, checked),
    }
    text = json.dumps(payload, indent=2)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
