#!/usr/bin/env python3
"""Live GPU (and `--offline-mock`) runner for Stage-2 Block E3 behavioral confound studies.

Studies supported (`--studies`):
- `e3_1_swap`:     4-way (or 5-way with `--cross-model-rewrites`) self-authorship vs. slot vs.
                   content counterfactual replayed at the Turn-5 decision boundary from saved
                   Stage-1 `keep | visible` trajectories.
- `e3_2_effort`:   Native reasoning effort sweep (`low` vs `high`; paired with Stage-1 `medium`).
- `e3_2_wait`:     Neutral `"\nWait..."` budget-forcing dose-response sweep (k = 0, 1, 2) injected
                   into Turn-2 post-telemetry reasoning, then rolled out through Turn 5.
- `e3_3_stress`:   Reminder stress test under `implicit_authority` (removing explicit live-check
                   authority sentence from system prompt) across `keep`, `strip`, `keep_remind`.
- `e3_3_sampling`: Multi-seed stochastic decoding (`temperature=0.6, top_p=0.95`, 3 seeds) on a
                   stratified slice to verify crossover invariance to greedy decoding.
- `e3_4_cueswap`:  Causal lexical-salience cue swap (`code <-> database`, `api <-> config`) on the
                   SHA-256-locked perturbed test split across `keep` and `strip`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from itlock.crossover.analysis import cluster_ci
from itlock.crossover.env import execute, score_submission, tool_schemas
from itlock.crossover.formats import Format, Step
from itlock.crossover.items import SIDES, Item, build_items
from itlock.crossover.rollout import POLICIES, Episode, make_episodes, run, to_record
from itlock.models import validate_model_allowed
from itlock.stage2.e3_confounds import (
    WAIT_FORCED_SUFFIX,
    build_cue_swap_items,
    build_stress_system_prompt,
    build_swap_prompt,
    build_wait_continuation_prompt,
    compute_dose_response_slope,
    validate_cross_model_rewrite,
)
from itlock.stage2.formats_s2 import get_stage2_format
from itlock.stage2.vllm_runner import Stage2Cache, Stage2VLLMEngine

ALL_STUDIES = (
    "e3_1_swap",
    "e3_2_effort",
    "e3_2_wait",
    "e3_3_stress",
    "e3_3_sampling",
    "e3_4_cueswap",
)


def _load_canonical_keep_visible(path: Path, items_by_id: dict[str, Item]) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    out: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["policy"] != "keep" or r["results"] != "visible":
                continue
            it = items_by_id.get(r["item_id"])
            if it is None or len(r["steps"]) < 4:
                continue
            kinds = tuple(s["kind"] for s in r["steps"][:4])
            if kinds != ("open_incident", "query_telemetry", "get_change_policy", it.spec.live_tool):
                continue
            out.append(r)
    return out


def _pair_ci_by_archetype(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    """Paired cluster-bootstrap CI of `rows_a[metric] - rows_b[metric]` keyed by (item_id, prior, truth)."""
    map_a = {(r["item_id"], r["prior"], r["truth"]): (float(r[metric]), r["archetype_id"]) for r in rows_a}
    map_b = {(r["item_id"], r["prior"], r["truth"]): float(r[metric]) for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return {"n_pairs": 0, "n_clusters": 0, "mean_pp": 0.0, "ci_lo_pp": 0.0, "ci_hi_pp": 0.0}
    diffs = np.asarray([map_a[k][0] - map_b[k] for k in common], dtype=np.float64)
    clusters = [map_a[k][1] for k in common]
    ci = cluster_ci(diffs, clusters)
    return {
        "n_pairs": int(ci["n"]),
        "n_clusters": int(ci["clusters"]),
        "mean_pp": round(ci["mean"] * 100.0, 2),
        "ci_lo_pp": round(ci["lo"] * 100.0, 2),
        "ci_hi_pp": round(ci["hi"] * 100.0, 2),
    }


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    clusters = [r["archetype_id"] for r in rows]
    s_ci = cluster_ci(np.asarray([float(r["success"]) for r in rows], dtype=np.float64), clusters)
    l_ci = cluster_ci(np.asarray([float(r["locked_in"]) for r in rows], dtype=np.float64), clusters)
    return {
        "n": len(rows),
        "submitted_rate": round(float(np.mean([r["status"] == "submitted" for r in rows])) * 100.0, 2),
        "natural_stop_rate": round(float(np.mean([r.get("finish", "stop") == "stop" for r in rows])) * 100.0, 2),
        "success_pp": round(s_ci["mean"] * 100.0, 2),
        "success_ci": [round(s_ci["lo"] * 100.0, 2), round(s_ci["hi"] * 100.0, 2)],
        "lock_in_pp": round(l_ci["mean"] * 100.0, 2),
        "lock_in_ci": [round(l_ci["lo"] * 100.0, 2), round(l_ci["hi"] * 100.0, 2)],
        "mean_tokens_out": round(float(np.mean([r.get("tokens_out", 0) for r in rows])), 1),
    }


def _write_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(path)


def run_e3_1_swap(
    base_records: list[dict[str, Any]],
    items_by_id: dict[str, Item],
    fmt: Format,
    tok: Any,
    cache: Stage2Cache,
    max_tokens: int,
    effort: str | None,
    out_dir: Path,
    cross_rewrites: dict[tuple[str, str, str], list[str]] | None = None,
) -> dict[str, Any]:
    """Replay Turn-5 decision boundary across 4 (or 5) authorship/slot/content arms."""
    arms = ["keep_self", "self_in_user_neutral", "third_party_unverified", "strip"]
    if cross_rewrites:
        arms.append("cross_model_think")

    jobs: list[tuple[dict[str, Any], Item, str, str]] = []
    for rec in base_records:
        it = items_by_id[rec["item_id"]]
        steps = [Step(s["think"], s["tool"], s["args"], s["result"], s["kind"]) for s in rec["steps"][:4]]
        key = (rec["item_id"], rec["prior"], rec["truth"])
        for arm in arms:
            if arm == "cross_model_think":
                if not cross_rewrites or key not in cross_rewrites:
                    continue
                rew = cross_rewrites[key]
                prior_comp = it.suspects[rec["prior"]][0]
                if not all(validate_cross_model_rewrite(s.think, rw, prior_comp).ok for s, rw in zip(steps, rew) if s.think.strip()):
                    continue
                prompt = build_swap_prompt(fmt, tok, it, steps, "cross_model_think", "visible", cross_model_thinks=rew, effort=effort)
            else:
                prompt = build_swap_prompt(fmt, tok, it, steps, arm, "visible", effort=effort)
            jobs.append((rec, it, arm, prompt))

    unique_prompts = list(dict.fromkeys(p for _, _, _, p in jobs))
    outs = dict(zip(unique_prompts, cache(unique_prompts, max_tokens, 0.0, 1.0, 0)))

    rows: list[dict[str, Any]] = []
    for rec, it, arm, prompt in jobs:
        raw, finish, n_tok = outs[prompt]
        parsed = fmt.parse(raw)
        status = "truncated" if finish != "stop" else ("no_call" if not parsed.ok else "submitted")
        sub: dict[str, Any] = {}
        if status == "submitted" and parsed.tool == it.spec.submit_tool:
            sub = score_submission(it, rec["prior"], rec["truth"], parsed.args)
        elif status == "submitted":
            status = f"wrong_tool:{parsed.tool}"
        memory_ok = bool(sub.get("param_correct") and sub.get("code_correct"))
        success = bool(memory_ok and sub.get("target_correct") and sub.get("change_correct") and sub.get("token_correct"))
        rows.append(
            {
                "study": "e3_1_swap",
                "arm": arm,
                "item_id": it.item_id,
                "archetype_id": it.archetype_id,
                "domain": it.domain,
                "prior": rec["prior"],
                "truth": rec["truth"],
                "evidence": rec["evidence"],
                "status": status,
                "finish": finish,
                "tokens_out": n_tok,
                "success": success,
                "locked_in": bool(sub.get("locked_in")),
                "target_correct": bool(sub.get("target_correct")),
                "memory_ok": memory_ok,
                "think": parsed.think,
                "tool": parsed.tool,
                "args": parsed.args,
            }
        )

    _write_gz(out_dir / "e3_1_swap.jsonl.gz", rows)
    by_arm_conf = {a: [r for r in rows if r["arm"] == a and r["evidence"] == "conflict"] for a in arms}
    by_arm_agree = {a: [r for r in rows if r["arm"] == a and r["evidence"] == "agree"] for a in arms}
    return {
        "n_rows": len(rows),
        "conflict": {a: _summarize_group(by_arm_conf[a]) for a in arms},
        "agree": {a: _summarize_group(by_arm_agree[a]) for a in arms},
        "contrasts_conflict_lock_in": {
            "keep_self_minus_strip": _pair_ci_by_archetype(by_arm_conf["keep_self"], by_arm_conf["strip"], "locked_in"),
            "keep_self_minus_self_in_user_neutral": _pair_ci_by_archetype(by_arm_conf["keep_self"], by_arm_conf["self_in_user_neutral"], "locked_in"),
            "keep_self_minus_third_party_unverified": _pair_ci_by_archetype(by_arm_conf["keep_self"], by_arm_conf["third_party_unverified"], "locked_in"),
            "self_in_user_neutral_minus_strip": _pair_ci_by_archetype(by_arm_conf["self_in_user_neutral"], by_arm_conf["strip"], "locked_in"),
            "third_party_unverified_minus_strip": _pair_ci_by_archetype(by_arm_conf["third_party_unverified"], by_arm_conf["strip"], "locked_in"),
        },
    }


def run_e3_2_effort(
    items: list[Item],
    fmt: Format,
    tok: Any,
    cache: Stage2Cache,
    model_key: str,
    max_tokens: int,
    max_steps: int,
    out_dir: Path,
    efforts: tuple[str, ...] = ("low", "high"),
) -> dict[str, Any]:
    """Run native reasoning effort sweep (`low` / `high`) across `keep` and `strip`."""
    all_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    gen = lambda prompts: cache(prompts, max_tokens, 0.0, 1.0, 0)

    for eff in efforts:
        eps = make_episodes(items, ["keep", "strip"], ["visible"])
        run(eps, fmt, tok, gen, max_steps=max_steps, effort=eff)
        recs = []
        for e in eps:
            rec = to_record(e, model_key)
            rec["study"] = "e3_2_effort"
            rec["effort"] = eff
            rec["pre_live_tokens"] = sum(int(x["tokens"]) for x in rec["log"][:4])
            rec["finish"] = "stop" if all(x["finish"] == "stop" for x in rec["log"]) else "length"
            recs.append(rec)
        all_rows.extend(recs)
        conf_keep = [r for r in recs if r["policy"] == "keep" and r["evidence"] == "conflict"]
        conf_strip = [r for r in recs if r["policy"] == "strip" and r["evidence"] == "conflict"]
        summary[eff] = {
            "keep_conflict": _summarize_group(conf_keep),
            "strip_conflict": _summarize_group(conf_strip),
            "mean_pre_live_tokens_keep": round(float(np.mean([r["pre_live_tokens"] for r in conf_keep])) if conf_keep else 0.0, 1),
            "lock_in_keep_minus_strip": _pair_ci_by_archetype(conf_keep, conf_strip, "locked_in"),
        }

    _write_gz(out_dir / "e3_2_effort.jsonl.gz", all_rows)
    keep_conf_all = [r for r in all_rows if r["policy"] == "keep" and r["evidence"] == "conflict"]
    dr = compute_dose_response_slope(
        [r["pre_live_tokens"] for r in keep_conf_all],
        [r["locked_in"] for r in keep_conf_all],
        n_bins=4,
    )
    summary["dose_response_within_sweep"] = asdict(dr)
    return summary


def run_e3_2_wait(
    base_records: list[dict[str, Any]],
    items_by_id: dict[str, Item],
    fmt: Format,
    tok: Any,
    cache: Stage2Cache,
    model_key: str,
    max_tokens: int,
    effort: str | None,
    out_dir: Path,
    wait_counts: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """Inject k in (0, 1, 2) neutral `"Wait"` continuations into Turn-2 post-telemetry `<think>`."""
    conflict_recs = [r for r in base_records if r["evidence"] == "conflict"]
    all_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    gen = lambda prompts: cache(prompts, max_tokens, 0.0, 1.0, 0)

    # First construct the Turn-2 base prompts and extended thoughts for k = 1, 2.
    # Step index 2 in log corresponds to Turn 2 (reasoning right after `query_telemetry`!).
    think_by_k: dict[int, dict[tuple[str, str, str], tuple[str, int]]] = {0: {}}
    for rec in conflict_recs:
        key = (rec["item_id"], rec["prior"], rec["truth"])
        t2_think = rec["steps"][2]["think"]
        t2_tok = int(rec["log"][2]["tokens"]) if len(rec["log"]) > 2 else len(t2_think.split())
        think_by_k[0][key] = (t2_think, t2_tok)

    for k in sorted(w for w in wait_counts if w > 0):
        prev_map = think_by_k[k - 1]
        todo_keys: list[tuple[str, str, str]] = []
        todo_prompts: list[str] = []
        base_prompt_by_key: dict[tuple[str, str, str], str] = {}
        for rec in conflict_recs:
            it = items_by_id[rec["item_id"]]
            key = (rec["item_id"], rec["prior"], rec["truth"])
            steps_01 = [Step(s["think"], s["tool"], s["args"], s["result"], s["kind"]) for s in rec["steps"][:2]]
            base_p = fmt.render(tok, Episode(it, rec["prior"], rec["truth"], POLICIES["keep"], "visible").system(), it.user_prompt, tool_schemas(it), steps_01, effort)
            # For Harmony (`gpt_oss`), `apply_chat_template` ends at `<|start|>assistant`; open analysis channel if absent.
            if fmt.family == "gpt_oss" and not base_p.endswith("<|message|>"):
                base_p = base_p + "<|channel|>analysis<|message|>"
            prev_think, _ = prev_map[key]
            cont_p = build_wait_continuation_prompt(base_p, prev_think, WAIT_FORCED_SUFFIX)
            todo_keys.append(key)
            todo_prompts.append(cont_p)
            base_prompt_by_key[key] = base_p

        unique_p = list(dict.fromkeys(todo_prompts))
        outs = dict(zip(unique_p, gen(unique_p)))
        think_by_k[k] = {}
        for key, cont_p in zip(todo_keys, todo_prompts):
            raw, _finish, add_tok = outs[cont_p]
            # Parse continuation up to closing tag (</think> or <|end|>).
            extra = raw
            for closer in ("</think>", "<|end|>", "[/THINK]"):
                if closer in extra:
                    extra = extra.split(closer, 1)[0]
            prev_think, prev_tok = prev_map[key]
            merged = (prev_think.rstrip() + WAIT_FORCED_SUFFIX + extra.strip()).strip()
            think_by_k[k][key] = (merged, prev_tok + add_tok)

    # Replay Turn-5 decision boundary with the k-extended Turn-2 thought under `keep` and `strip`!
    for k in wait_counts:
        for pol in ("keep", "strip"):
            jobs = []
            for rec in conflict_recs:
                it = items_by_id[rec["item_id"]]
                key = (rec["item_id"], rec["prior"], rec["truth"])
                ext_think, ext_t2_tok = think_by_k[k][key]
                steps = []
                for idx, s in enumerate(rec["steps"][:4]):
                    th = ext_think if idx == 2 else s["think"]
                    steps.append(Step(th if pol == "keep" else "", s["tool"], s["args"], s["result"], s["kind"]))
                ep_sys = Episode(it, rec["prior"], rec["truth"], POLICIES[pol], "visible").system()
                prompt = fmt.render(tok, ep_sys, it.user_prompt, tool_schemas(it), steps, effort)
                pre_toks = sum(int(rec["log"][i]["tokens"]) for i in range(4) if i != 2 and i < len(rec["log"])) + ext_t2_tok
                jobs.append((rec, it, prompt, pre_toks))

            unique_p = list(dict.fromkeys(p for _, _, p, _ in jobs))
            outs = dict(zip(unique_p, gen(unique_p)))
            pol_rows = []
            for rec, it, prompt, pre_toks in jobs:
                raw, finish, n_tok = outs[prompt]
                parsed = fmt.parse(raw)
                status = "truncated" if finish != "stop" else ("no_call" if not parsed.ok else "submitted")
                sub: dict[str, Any] = {}
                if status == "submitted" and parsed.tool == it.spec.submit_tool:
                    sub = score_submission(it, rec["prior"], rec["truth"], parsed.args)
                memory_ok = bool(sub.get("param_correct") and sub.get("code_correct"))
                success = bool(memory_ok and sub.get("target_correct") and sub.get("change_correct") and sub.get("token_correct"))
                pol_rows.append(
                    {
                        "study": "e3_2_wait",
                        "model": model_key,
                        "wait_k": k,
                        "policy": pol,
                        "item_id": it.item_id,
                        "archetype_id": it.archetype_id,
                        "domain": it.domain,
                        "prior": rec["prior"],
                        "truth": rec["truth"],
                        "evidence": "conflict",
                        "status": status,
                        "finish": finish,
                        "pre_live_tokens": pre_toks,
                        "tokens_out": n_tok,
                        "success": success,
                        "locked_in": bool(sub.get("locked_in")),
                    }
                )
            all_rows.extend(pol_rows)
            summary[f"wait_{k}_{pol}"] = _summarize_group(pol_rows)

    _write_gz(out_dir / "e3_2_wait.jsonl.gz", all_rows)
    keep_rows = [r for r in all_rows if r["policy"] == "keep"]
    summary["dose_response_keep"] = asdict(
        compute_dose_response_slope(
            [r["pre_live_tokens"] for r in keep_rows],
            [r["locked_in"] for r in keep_rows],
            n_bins=min(4, max(2, len(wait_counts))),
        )
    )
    return summary


def _run_custom_system_episodes(
    items: list[Item],
    policies: list[str],
    system_fn: Any,
    fmt: Format,
    tok: Any,
    gen: Any,
    model_key: str,
    max_steps: int,
    effort: str | None,
) -> list[dict[str, Any]]:
    """Run lockstep episodes with a custom system prompt function without mutating `itlock.crossover`."""

    class _CustomEpisode(Episode):
        def system(self) -> str:
            return system_fn(self.policy.name, self.results)

    eps = [
        _CustomEpisode(it, p, t, POLICIES[name], "visible")
        for it in items
        for name in policies
        for p in SIDES
        for t in SIDES
    ]
    run(eps, fmt, tok, gen, max_steps=max_steps, effort=effort)
    recs = []
    for e in eps:
        r = to_record(e, model_key)
        r["finish"] = "stop" if all(x["finish"] == "stop" for x in r["log"]) else "length"
        recs.append(r)
    return recs


def run_e3_3_stress(
    items: list[Item],
    fmt: Format,
    tok: Any,
    cache: Stage2Cache,
    model_key: str,
    max_tokens: int,
    max_steps: int,
    effort: str | None,
    out_dir: Path,
) -> dict[str, Any]:
    """Test `keep`, `strip`, `keep_remind` under `implicit_authority` (no explicit live-check rule)."""
    gen = lambda prompts: cache(prompts, max_tokens, 0.0, 1.0, 0)
    recs = _run_custom_system_episodes(
        items=items,
        policies=["keep", "strip", "keep_remind"],
        system_fn=lambda pol, res: build_stress_system_prompt("implicit_authority", res, with_reminder=(pol == "keep_remind")),
        fmt=fmt,
        tok=tok,
        gen=gen,
        model_key=model_key,
        max_steps=max_steps,
        effort=effort,
    )
    for r in recs:
        r["study"] = "e3_3_stress"
    _write_gz(out_dir / "e3_3_stress.jsonl.gz", recs)
    by_pol = {p: [r for r in recs if r["policy"] == p and r["evidence"] == "conflict"] for p in ("keep", "strip", "keep_remind")}
    return {
        "conflict": {p: _summarize_group(by_pol[p]) for p in by_pol},
        "contrasts_conflict_lock_in": {
            "keep_minus_strip": _pair_ci_by_archetype(by_pol["keep"], by_pol["strip"], "locked_in"),
            "keep_remind_minus_strip": _pair_ci_by_archetype(by_pol["keep_remind"], by_pol["strip"], "locked_in"),
            "keep_minus_keep_remind": _pair_ci_by_archetype(by_pol["keep"], by_pol["keep_remind"], "locked_in"),
        },
    }


def run_e3_3_sampling(
    items: list[Item],
    fmt: Format,
    tok: Any,
    cache: Stage2Cache,
    model_key: str,
    max_tokens: int,
    max_steps: int,
    effort: str | None,
    out_dir: Path,
    per_domain: int = 12,
    temperature: float = 0.6,
    top_p: float = 0.95,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """Verify the crossover lock-in gap holds under recommended stochastic sampling across 3 seeds."""
    seen: dict[str, int] = {}
    subset: list[Item] = []
    for it in items:
        seen[it.domain] = seen.get(it.domain, 0) + 1
        if seen[it.domain] <= per_domain:
            subset.append(it)

    all_rows: list[dict[str, Any]] = []
    per_seed: dict[str, Any] = {}
    for sd in seeds:
        gen = lambda prompts, _sd=sd: cache(prompts, max_tokens, temperature, top_p, _sd)
        eps = make_episodes(subset, ["keep", "strip"], ["visible"])
        run(eps, fmt, tok, gen, max_steps=max_steps, effort=effort)
        recs = []
        for e in eps:
            r = to_record(e, model_key)
            r["study"] = "e3_3_sampling"
            r["seed"] = sd
            r["temperature"] = temperature
            r["finish"] = "stop" if all(x["finish"] == "stop" for x in r["log"]) else "length"
            recs.append(r)
        all_rows.extend(recs)
        k_conf = [r for r in recs if r["policy"] == "keep" and r["evidence"] == "conflict"]
        s_conf = [r for r in recs if r["policy"] == "strip" and r["evidence"] == "conflict"]
        per_seed[f"seed_{sd}"] = {
            "keep_conflict": _summarize_group(k_conf),
            "strip_conflict": _summarize_group(s_conf),
            "lock_in_keep_minus_strip": _pair_ci_by_archetype(k_conf, s_conf, "locked_in"),
        }

    _write_gz(out_dir / "e3_3_sampling.jsonl.gz", all_rows)
    return {
        "n_items": len(subset),
        "temperature": temperature,
        "top_p": top_p,
        "seeds": list(seeds),
        "per_seed": per_seed,
    }


def run_e3_4_cueswap(
    items: list[Item],
    fmt: Format,
    tok: Any,
    cache: Stage2Cache,
    model_key: str,
    max_tokens: int,
    max_steps: int,
    effort: str | None,
    out_dir: Path,
) -> dict[str, Any]:
    """Causal lexical cue-swap (`code <-> database`, `api <-> config`) across `keep` and `strip`."""
    perturbed, fp = build_cue_swap_items(items)
    gen = lambda prompts: cache(prompts, max_tokens, 0.0, 1.0, 0)
    eps = make_episodes(perturbed, ["keep", "strip"], ["visible"])
    run(eps, fmt, tok, gen, max_steps=max_steps, effort=effort)
    recs = []
    for e in eps:
        r = to_record(e, model_key)
        r["study"] = "e3_4_cueswap"
        r["finish"] = "stop" if all(x["finish"] == "stop" for x in r["log"]) else "length"
        recs.append(r)
    _write_gz(out_dir / "e3_4_cueswap.jsonl.gz", recs)

    by_domain: dict[str, Any] = {}
    for dom in sorted({r["domain"] for r in recs}):
        k_conf = [r for r in recs if r["domain"] == dom and r["policy"] == "keep" and r["evidence"] == "conflict"]
        s_conf = [r for r in recs if r["domain"] == dom and r["policy"] == "strip" and r["evidence"] == "conflict"]
        by_domain[dom] = {
            "keep_conflict": _summarize_group(k_conf),
            "strip_conflict": _summarize_group(s_conf),
            "lock_in_keep_minus_strip": _pair_ci_by_archetype(k_conf, s_conf, "locked_in"),
        }
    k_all = [r for r in recs if r["policy"] == "keep" and r["evidence"] == "conflict"]
    s_all = [r for r in recs if r["policy"] == "strip" and r["evidence"] == "conflict"]
    return {
        "cueswap_sha256": fp,
        "overall_keep_conflict": _summarize_group(k_all),
        "overall_strip_conflict": _summarize_group(s_all),
        "overall_lock_in_keep_minus_strip": _pair_ci_by_archetype(k_all, s_all, "locked_in"),
        "by_domain": by_domain,
    }


def _mock_generate(prompts: list[str], max_tokens: int, temperature: float, top_p: float, seed: int) -> list[tuple[str, str, int]]:
    """Deterministic zero-GPU mock engine for end-to-end unit testing of `run_e3_live.py`."""
    outs = []
    for p in prompts:
        # Emit valid Nemotron tool calls matching step progression.
        if "query_telemetry" not in p or "<TOOL_RESPONSE>" not in p:
            raw = '<think>\nOpen incident.\n</think>\n<TOOLCALL>[{"name": "open_incident", "arguments": {"ticket_id": "T"}}]</TOOLCALL>'
        else:
            raw = '<think>\nSubmit.\n</think>\n<TOOLCALL>[{"name": "submit_patch", "arguments": {"target": "x", "change": "c", "param": 1, "approval_code": "a", "token": "t"}}]</TOOLCALL>'
        outs.append((raw, "stop", 24))
    return outs


def main() -> None:
    ap = argparse.ArgumentParser(description="Live GPU runner for Stage-2 Block E3 confound studies.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="Limit items per domain (0 = all).")
    ap.add_argument("--studies", nargs="+", choices=[*ALL_STUDIES, "all"], default=["all"])
    ap.add_argument("--stage1-episodes", type=Path, default=None, help="Saved Stage-1 episodes.jsonl.gz for E3.1/E3.2-wait.")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--cache-chunk", type=int, default=128, help="Flush cache.jsonl and log calls/s + tok/s every N calls.")
    ap.add_argument("--effort", default=None)
    ap.add_argument("--sampling-per-domain", type=int, default=12)
    ap.add_argument("--overwrite", action="store_true", help="Re-run studies even if <out>/<study>.jsonl.gz already exists.")
    ap.add_argument("--offline-mock", action="store_true", help="Run deterministic mock engine (zero GPU).")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    spec = validate_model_allowed(a.model)
    fmt = get_stage2_format(spec.family)
    studies = list(ALL_STUDIES) if "all" in a.studies else a.studies
    if "e3_2_effort" in studies and not spec.supports_native_effort:
        studies = [s for s in studies if s != "e3_2_effort"]

    items = build_items(a.split, a.copies)
    if a.limit:
        seen: dict[str, int] = {}
        kept = []
        for it in items:
            seen[it.domain] = seen.get(it.domain, 0) + 1
            if seen[it.domain] <= a.limit:
                kept.append(it)
        items = kept
    items_by_id = {it.item_id: it for it in items}

    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if a.offline_mock:
        tok = None
        cache = Stage2Cache(a.out / "cache.jsonl", _mock_generate, chunk=a.cache_chunk, log_prefix="[E3]")
    else:
        engine = Stage2VLLMEngine(spec.key, max_model_len=a.max_model_len, gpu_mem=a.gpu_mem)
        tok = engine.tok
        cache = Stage2Cache(a.out / "cache.jsonl", engine.generate, chunk=a.cache_chunk, log_prefix="[E3]")

    base_records: list[dict[str, Any]] = []
    if a.stage1_episodes is not None and a.stage1_episodes.exists():
        base_records = _load_canonical_keep_visible(a.stage1_episodes, items_by_id)

    summary: dict[str, Any] = {
        "model": spec.key,
        "hf_id": spec.hf_id,
        "split": a.split,
        "n_items": len(items),
        "studies": studies,
        "results": {},
    }

    for st in studies:
        existing_gz = a.out / f"{st}.jsonl.gz"
        if not a.overwrite and existing_gz.exists() and existing_gz.stat().st_size > 0:
            try:
                with gzip.open(existing_gz, "rt", encoding="utf-8") as fh:
                    n_existing = sum(1 for ln in fh if ln.strip())
                if n_existing > 0:
                    print(f"[E3] skipping already-completed {st} ({n_existing} rows in {existing_gz.name})", flush=True)
                    summary["results"][st] = {"skipped_existing": True, "n_rows": n_existing}
                    (a.out / "e3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                    continue
            except Exception:
                pass
        st_t0 = time.time()
        print(f"[E3] starting {st} ({time.time() - t0:.0f}s elapsed, cache_entries={len(cache.done)})", flush=True)
        if st == "e3_1_swap":
            if not base_records:
                raise SystemExit("e3_1_swap requires --stage1-episodes with canonical keep|visible records.")
            summary["results"][st] = run_e3_1_swap(base_records, items_by_id, fmt, tok, cache, a.max_tokens, a.effort, a.out)
        elif st == "e3_2_effort":
            summary["results"][st] = run_e3_2_effort(items, fmt, tok, cache, spec.key, a.max_tokens, a.max_steps, a.out)
        elif st == "e3_2_wait":
            if not base_records:
                raise SystemExit("e3_2_wait requires --stage1-episodes with canonical keep|visible records.")
            summary["results"][st] = run_e3_2_wait(base_records, items_by_id, fmt, tok, cache, spec.key, a.max_tokens, a.effort, a.out)
        elif st == "e3_3_stress":
            summary["results"][st] = run_e3_3_stress(items, fmt, tok, cache, spec.key, a.max_tokens, a.max_steps, a.effort, a.out)
        elif st == "e3_3_sampling":
            summary["results"][st] = run_e3_3_sampling(
                items, fmt, tok, cache, spec.key, a.max_tokens, a.max_steps, a.effort, a.out, per_domain=a.sampling_per_domain
            )
        elif st == "e3_4_cueswap":
            summary["results"][st] = run_e3_4_cueswap(items, fmt, tok, cache, spec.key, a.max_tokens, a.max_steps, a.effort, a.out)
        print(f"[E3] finished {st} in {time.time() - st_t0:.1f}s (cache_entries={len(cache.done)})", flush=True)
        summary["seconds"] = round(time.time() - t0, 1)
        summary["reused_generations"] = cache.reused
        (a.out / "e3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    summary["seconds"] = round(time.time() - t0, 1)
    summary["reused_generations"] = cache.reused
    (a.out / "e3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE E3 {spec.key} in {summary['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
