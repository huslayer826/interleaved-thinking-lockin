#!/usr/bin/env python3
"""Live vLLM (and `--offline-mock`) runner for Stage-2 Block E2 fresh Crossover-v2 (5-turn & 7-turn)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from itlock.crossover.analysis import cluster_ci
from itlock.crossover.env import NOTE_SYSTEM, NOTED, REMINDER, REMOVED, RESULTS, RESULTS_RULE, SYSTEM_PROMPT, note_request
from itlock.crossover.formats import Format, Step
from itlock.crossover.items import SIDES, Side
from itlock.crossover.rollout import POLICIES, Policy
from itlock.models import validate_model_allowed
from itlock.stage2.e2_crossover_v2 import (
    Stage2ExtendedItem,
    build_stage2_items,
    execute_v2,
    fingerprint_v2,
    score_submission_v2,
    tool_schemas_v2,
)
from itlock.stage2.formats_s2 import get_stage2_format
from itlock.stage2.vllm_runner import Stage2Cache, Stage2VLLMEngine


@dataclass
class EpisodeV2:
    item: Stage2ExtendedItem
    prior: Side
    truth: Side
    policy: Policy
    results: str
    steps: list[Step] = field(default_factory=list)
    log: list[dict[str, Any]] = field(default_factory=list)
    status: str = "running"
    submission: dict[str, Any] | None = None

    def view(self) -> list[Step]:
        n = len(self.steps)
        out = []
        for i, s in enumerate(self.steps):
            keep = self.policy.keep == "all" or (self.policy.keep == "last" and i == n - 1)
            res = s.result
            if self.results != "visible" and i < n - 1:
                res = NOTED.format(note=s.note) if self.results == "notes" and s.note else REMOVED
            out.append(Step(s.think if keep else "", s.tool, s.args, res, s.kind))
        return out

    def system(self) -> str:
        return SYSTEM_PROMPT + RESULTS_RULE[self.results] + (REMINDER if self.policy.remind else "")


def run_v2(
    episodes: list[EpisodeV2],
    fmt: Format,
    tok: Any,
    cache: Stage2Cache,
    max_tokens: int,
    max_steps: int,
    effort: str | None = None,
    t0: float | None = None,
) -> None:
    notes: dict[str, tuple[str, int]] = {}
    t_start = t0 or time.time()
    for turn in range(max_steps):
        active = [e for e in episodes if e.status == "running"]
        if not active:
            return
        prompts = [
            fmt.render(tok, e.system(), e.item.user_prompt, tool_schemas_v2(e.item), e.view(), effort)
            for e in active
        ]
        t_turn = time.time()
        unique = list(dict.fromkeys(prompts))
        outs = dict(zip(unique, cache(unique, max_tokens, 0.0, 1.0, 0)))
        fresh: list[tuple[Step, str]] = []
        turn_toks = 0
        for e, prompt in zip(active, prompts):
            raw, finish, n_tok = outs[prompt]
            turn_toks += int(n_tok)
            parsed = fmt.parse(raw)
            entry: dict[str, Any] = {
                "turn": turn,
                "raw": raw,
                "finish": finish,
                "tokens": n_tok,
                "prompt_chars": len(prompt),
                "think": parsed.think,
                "tool": parsed.tool,
                "args": parsed.args,
                "native": parsed.native,
            }
            e.log.append(entry)
            if finish != "stop":
                e.status = "truncated"
                continue
            if not parsed.ok:
                e.status = "no_call"
                continue
            txt, kind, done = execute_v2(e.item, e.prior, e.truth, parsed.tool, parsed.args)
            entry["kind"] = kind
            e.steps.append(Step(parsed.think, parsed.tool, parsed.args, txt, kind))
            if e.results == "notes" and not done and kind != "error":
                req = note_request(e.item.base, parsed.tool, parsed.args, txt)
                fresh.append((e.steps[-1], fmt.render(tok, NOTE_SYSTEM, req, [], [], effort)))
            if done:
                e.status = "submitted"
                e.submission = score_submission_v2(e.item, e.prior, e.truth, parsed.args)
        todo = [p for p in dict.fromkeys(p for _, p in fresh) if p not in notes]
        if todo:
            note_outs = cache(todo, max_tokens, 0.0, 1.0, 0)
            turn_toks += sum(int(n) for _, _, n in note_outs)
            notes.update(
                {
                    p: (fmt.answer(raw) if finish == "stop" else "", n)
                    for p, (raw, finish, n) in zip(todo, note_outs)
                }
            )
        for step, p in fresh:
            step.note, step.note_tokens = notes[p]
        dt_turn = max(time.time() - t_turn, 1e-6)
        n_calls = len(unique) + len(todo)
        print(
            f"[E2] [{time.time() - t_start:6.0f}s] turn {turn}: {n_calls} gens "
            f"({n_calls / dt_turn:.2f} calls/s, {turn_toks / dt_turn:.1f} tok/s, active={len(active)})",
            flush=True,
        )
    for e in episodes:
        if e.status == "running":
            e.status = "out_of_steps"


def to_record_v2(e: EpisodeV2, model_key: str) -> dict[str, Any]:
    sub = e.submission or {}
    return {
        "model": model_key,
        "horizon_mode": e.item.horizon_mode,
        "item_id": e.item.item_id,
        "archetype_id": e.item.archetype_id,
        "domain": e.item.domain,
        "prior": e.prior,
        "truth": e.truth,
        "evidence": "agree" if e.prior == e.truth else "conflict",
        "policy": e.policy.name,
        "results": e.results,
        "status": e.status,
        "finish": "stop" if all(x["finish"] == "stop" for x in e.log) else "length",
        "success": bool(sub.get("success")),
        "memory_ok": bool(sub.get("memory_ok")),
        "target_correct": bool(sub.get("target_correct")),
        "locked_in": bool(sub.get("locked_in")),
        "slot_correct": bool(sub.get("slot_correct")),
        "n_turns": len(e.log),
        "tokens_out": sum(int(x["tokens"]) for x in e.log),
        "note_tokens": sum(int(s.note_tokens) for s in e.steps),
        "steps": [{"think": s.think, "tool": s.tool, "args": s.args, "result": s.result, "kind": s.kind, "note": s.note} for s in e.steps],
        "log": e.log,
    }


def _mock_generate(prompts: list[str], max_tokens: int, temperature: float, top_p: float, seed: int) -> list[tuple[str, str, int]]:
    return [('<think>\nProceed.\n</think>\n<TOOLCALL>[{"name": "open_incident", "arguments": {"ticket_id": "S2-00000"}}]</TOOLCALL>', "stop", 20) for _ in prompts]


def main() -> None:
    ap = argparse.ArgumentParser(description="Live vLLM runner for Stage-2 Block E2 fresh Crossover-v2.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--horizon", choices=["standard_5turn", "extended_7turn"], default="extended_7turn")
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="Limit items per domain (0 = all).")
    ap.add_argument("--policies", nargs="+", default=["keep", "strip", "last1", "keep_remind"])
    ap.add_argument("--results", nargs="+", choices=RESULTS, default=["visible", "notes", "removed"])
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--cache-chunk", type=int, default=256)
    ap.add_argument("--min-submitted-pp", type=float, default=0.0, help="If >0, exit 2 when overall submitted_pp is below threshold (useful for dev smoke gates).")
    ap.add_argument("--offline-mock", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    spec = validate_model_allowed(a.model)
    fmt = get_stage2_format(spec.family)
    items = build_stage2_items(split=a.split, copies=a.copies, horizon_mode=a.horizon)
    if a.limit:
        seen: dict[str, int] = {}
        kept = []
        for it in items:
            seen[it.domain] = seen.get(it.domain, 0) + 1
            if seen[it.domain] <= a.limit:
                kept.append(it)
        items = kept

    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.offline_mock:
        tok = None
        cache = Stage2Cache(a.out / "cache.jsonl", _mock_generate, chunk=a.cache_chunk)
    else:
        engine = Stage2VLLMEngine(
            spec.key,
            max_model_len=a.max_model_len,
            gpu_mem=a.gpu_mem,
            tensor_parallel_size=a.tensor_parallel_size,
        )
        tok = engine.tok
        cache = Stage2Cache(a.out / "cache.jsonl", engine.generate, chunk=a.cache_chunk)

    eps = [
        EpisodeV2(it, p, t, POLICIES[pol], res)
        for it in items
        for pol in a.policies
        for res in a.results
        for p in SIDES
        for t in SIDES
    ]
    run_v2(eps, fmt, tok, cache, a.max_tokens, a.max_steps, a.effort, t0=t0)
    recs = [to_record_v2(e, spec.key) for e in eps]

    ep_path = a.out / "episodes.jsonl.gz"
    tmp = ep_path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(ep_path)

    cells: dict[str, Any] = {}
    for pol in a.policies:
        for res in a.results:
            for ev in ("agree", "conflict"):
                sub = [r for r in recs if r["policy"] == pol and r["results"] == res and r["evidence"] == ev]
                if not sub:
                    continue
                cl = [r["archetype_id"] for r in sub]
                s_ci = cluster_ci(np.asarray([float(r["success"]) for r in sub]), cl)
                l_ci = cluster_ci(np.asarray([float(r["locked_in"]) for r in sub]), cl)
                cells[f"{pol}|{res}|{ev}"] = {
                    "n": len(sub),
                    "submitted_pp": round(float(np.mean([r["status"] == "submitted" for r in sub])) * 100.0, 2),
                    "natural_stop_pp": round(float(np.mean([r["finish"] == "stop" for r in sub])) * 100.0, 2),
                    "success_pp": round(s_ci["mean"] * 100.0, 2),
                    "success_ci": [round(s_ci["lo"] * 100.0, 2), round(s_ci["hi"] * 100.0, 2)],
                    "lock_in_pp": round(l_ci["mean"] * 100.0, 2),
                    "lock_in_ci": [round(l_ci["lo"] * 100.0, 2), round(l_ci["hi"] * 100.0, 2)],
                }

    overall_sub_pp = round(float(np.mean([r["status"] == "submitted" for r in recs])) * 100.0, 2) if recs else 0.0
    summary = {
        "model": spec.key,
        "hf_id": spec.hf_id,
        "split": a.split,
        "horizon": a.horizon,
        "n_items": len(items),
        "n_episodes": len(recs),
        "overall_submitted_pp": overall_sub_pp,
        "fingerprint": fingerprint_v2(items),
        "seconds": round(time.time() - t0, 1),
        "reused_generations": cache.reused,
        "cells": cells,
    }
    (a.out / "e2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE E2 {spec.key} ({a.split}/{a.horizon}) submitted={overall_sub_pp}% in {summary['seconds']}s", flush=True)
    if a.min_submitted_pp > 0.0 and overall_sub_pp < a.min_submitted_pp:
        print(f"[E2] FAIL_SMOKE_GATE overall_submitted_pp={overall_sub_pp} < {a.min_submitted_pp}", flush=True)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
