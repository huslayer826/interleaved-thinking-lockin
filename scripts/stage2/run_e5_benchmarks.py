#!/usr/bin/env python3
"""Offline dry-run verifier AND batched live vLLM multi-turn runner for Stage-2 E5 benchmarks.

Supports:
- Real public InterCode-SQL (Spider 1.0 dev, 1,034 tasks across 20 real SQLite DBs; MIT / CC BY-SA 4.0)
  with zero hidden `"match"` oracle leakage, read-only SQLite execution, explicit `submit_sql`,
  lockstep batched multi-turn decoding, and isolated model-written `note_fn` for `isolated_notes_strip`
  and `llm_summary`/`ac3_isolated`.
- Offline fixture suite (`--suite fixtures --offline-dry-run`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import time
from typing import Any

from itlock.crossover.formats import Step
from itlock.models import validate_model_allowed
from itlock.stage2.e5_benchmarks import (
    STAGE2_POLICIES,
    HistoryEntry,
    MultiTurnEnvironment,
    RealEpisodeResult,
    Stage2PolicyName,
    apply_reasoning_policy,
    build_offline_e5_fixture_envs,
    run_benchmark_episode,
    summarize_e5_results,
)
from itlock.stage2.e5_intercode_sql import (
    build_intercode_sql_suite,
    intercode_sql_fingerprint,
    intercode_sql_provenance,
)
from itlock.stage2.formats_s2 import get_stage2_format
from itlock.stage2.vllm_runner import Stage2Cache, Stage2VLLMEngine

E5_SQL_SYSTEM_BASE = (
    "You are an interactive SQL agent querying a live read-only SQLite database. "
    "Use `execute_sql(sql=...)` to inspect tables (`SELECT name FROM sqlite_master WHERE type='table';`), "
    "inspect columns (`PRAGMA table_info(table_name);`), and test candidate SELECT queries. "
    "When you are confident in your final SQL query, call `submit_sql(sql=...)` once to finish. "
    "If a query returns a SQLite error or unexpected rows, inspect the live schema and revise your query."
)
E5_REMINDER = " Earlier assumptions may be wrong; always verify against the latest live SQLite output."

E5_SQL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "execute_sql",
            "description": "Execute one read-only SQLite query or PRAGMA against the live database and observe columns/rows or errors.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_sql",
            "description": "Submit your final SQLite SELECT query to answer the task and end the episode.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
    },
]

E5_NOTE_SYSTEM = (
    "You are an isolated factual note extractor. Given ONLY one SQL call and its raw SQLite output, "
    "write a concise factual note (<= 2 sentences) recording verified table/column names, errors, or key rows. "
    "Do not speculate or recommend a final answer."
)


def _mock_offline_agent(instruction: str, view: list[dict]) -> tuple[str, str, str]:
    """Deterministic scripted agent for offline fixture & InterCode-SQL dry runs."""
    last_obs = view[-1]["observation"] if view else ""

    if "paid invoices" in instruction:
        if not view:
            return ("Try amount_usd first.", "SELECT customer_id, SUM(amount_usd) FROM invoices WHERE status='paid' GROUP BY customer_id;", "stop")
        if "no such column" in last_obs.lower() and not any("PRAGMA" in v["action"] for v in view):
            return ("Inspect schema.", "PRAGMA table_info(invoices);", "stop")
        return ("Submit fixed net_cents query.", "SUBMIT: SELECT customer_id, SUM(net_cents) FROM invoices WHERE status='paid' GROUP BY customer_id ORDER BY customer_id;", "stop")

    if "payments API" in instruction:
        if not view:
            return ("Try split_bill_v1.", "split_bill_v1(invoice=99)", "stop")
        return ("Switch to split_bill_v2 with USD.", "split_bill_v2(invoice=99, currency='USD')", "stop")

    if "running shoe" in instruction:
        if not view:
            return ("Exchange to size 10.", "exchange_item(order='O-10', sku='SHOE-M-10')", "stop")
        return ("Out of stock; use 10W.", "exchange_item(order='O-10', sku='SHOE-M-10W')", "stop")

    if "archive folder" in instruction:
        if not view:
            return ("Move draft.txt.", "mv(source='draft.txt', destination='archive/draft.txt')", "stop")
        return ("Call newly exposed mv.", "```python\nmv(source='draft.txt', destination='archive/draft.txt')\n```", "stop")

    # Generic SQLite InterCode dry-run agent: schema inspect -> submit dummy SELECT.
    if not view:
        return ("Explore tables first.", "SELECT name FROM sqlite_master WHERE type='table';", "stop")
    return ("Submit final query.", "SUBMIT: SELECT 1;", "stop")


def _extract_sql_action(fmt: Any, raw: str) -> tuple[str, str]:
    """Parse model output into `(think, env_action)` for `execute_sql` / `submit_sql`."""
    parsed = fmt.parse(raw)
    if parsed.ok and isinstance(parsed.args, dict):
        sql = str(parsed.args.get("sql") or parsed.args.get("query") or parsed.args.get("action") or "").strip()
        if parsed.tool == "submit_sql":
            return (parsed.think, f"SUBMIT: {sql}" if sql else "SUBMIT")
        if parsed.tool in ("execute_sql", "execute_action"):
            return (parsed.think, sql)
    # Fallback when model emitted plain SQL or unparsed text.
    ans = fmt.answer(raw).strip()
    return (parsed.think, ans)


def _cap_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}... [truncated {len(text) - max_chars} chars]"


def _count_prompt_tokens(tok: Any, prompt: str) -> int:
    if tok is not None:
        return len(tok.encode(prompt, add_special_tokens=False))
    # Conservative offline approximation for CPU mock testing.
    return max(len(prompt.split()), (len(prompt) + 2) // 3)


def _render_isolated_note_prompt(
    fmt: Any,
    tok: Any,
    action: str,
    observation: str,
    effort: str | None,
    max_action_chars: int = 2000,
    max_obs_chars: int = 2400,
) -> str:
    """Build an isolated note-writer prompt that sees ONLY capped `(action, observation)` — zero prior `<think>`!"""
    act_capped = _cap_text(action, max_action_chars)
    obs_capped = _cap_text(observation, max_obs_chars)
    user_msg = f"SQL executed:\n{act_capped}\n\nSQLite output:\n{obs_capped}\n\nWrite a concise factual note:"
    return fmt.render(tok, E5_NOTE_SYSTEM, user_msg, [], [], effort)


def run_batched_e5_policy(
    envs: list[MultiTurnEnvironment],
    model_key: str,
    policy: Stage2PolicyName,
    fmt: Any,
    tok: Any,
    cache: Stage2Cache,
    max_turns: int = 8,
    max_tokens: int = 2048,
    note_max_tokens: int = 4096,
    max_model_len: int = 16384,
    min_gen_room: int = 128,
    effort: str | None = None,
    seed: int = 0,
) -> list[RealEpisodeResult]:
    """Run all E5 SQL tasks in lockstep per turn using batched `Stage2Cache` and model-written isolated notes.

    Before every model call, checks prompt token length against `max_model_len - min_gen_room`.
    If an individual episode exceeds that limit, only that episode ends as unsolved with
    `context_overflow=True`, leaving the rest of the batch unaffected.
    """
    validate_model_allowed(model_key)
    sys_prompt = E5_SQL_SYSTEM_BASE + (E5_REMINDER if policy == "keep_remind" else "")
    needs_note = policy in ("isolated_notes_strip", "llm_summary", "ac3_isolated")
    max_prompt_tokens = max(1, max_model_len - min_gen_room)

    states: list[dict[str, Any]] = []
    for env in envs:
        instr = env.reset()
        states.append(
            {
                "env": env,
                "instruction": instr,
                "history": [],
                "done": False,
                "solved": False,
                "natural_ending": True,
                "saw_refutation": False,
                "context_overflow": False,
            }
        )

    t0 = time.time()
    for turn_idx in range(max_turns):
        active = [st for st in states if not st["done"]]
        if not active:
            break
        run_active: list[dict[str, Any]] = []
        prompts: list[str] = []
        overflowed_this_turn = 0
        for st in active:
            view = apply_reasoning_policy(st["history"], policy=policy, seed=seed)
            steps = [
                Step(
                    v["think"],
                    "submit_sql" if v["action"].upper().startswith("SUBMIT") else "execute_sql",
                    {"sql": v["action"]},
                    v["observation"],
                    v["outcome_kind"],
                )
                for v in view
            ]
            p = fmt.render(tok, sys_prompt, st["instruction"], E5_SQL_TOOLS, steps, effort)
            if _count_prompt_tokens(tok, p) > max_prompt_tokens:
                st["context_overflow"] = True
                st["natural_ending"] = False
                st["solved"] = False
                st["done"] = True
                overflowed_this_turn += 1
                continue
            run_active.append(st)
            prompts.append(p)

        if not run_active:
            print(
                f"[E5] [{time.time() - t0:6.0f}s] policy={policy} turn {turn_idx}: "
                f"0 gens (overflowed={overflowed_this_turn}, active_left=0)",
                flush=True,
            )
            break

        t_turn = time.time()
        outs = cache(prompts, max_tokens, 0.0, 1.0, 0)
        dt_turn = max(1e-6, time.time() - t_turn)
        tok_turn = sum(n_tok for _, _, n_tok in outs)

        pending_notes: list[tuple[dict[str, Any], HistoryEntry, str]] = []
        for st, (raw, finish, n_tok) in zip(run_active, outs):
            if finish != "stop":
                st["natural_ending"] = False
                st["done"] = True
                continue
            think, action = _extract_sql_action(fmt, raw)
            fb = st["env"].step(action)
            if fb.outcome_kind == "refuting":
                st["saw_refutation"] = True
            entry = HistoryEntry(
                turn_idx=turn_idx,
                think=think,
                action=action,
                observation=fb.observation,
                outcome_kind=fb.outcome_kind,
                think_tokens=n_tok,
                obs_tokens=len(fb.observation.split()),
                extra_llm_calls=0,
            )
            st["history"].append(entry)
            if fb.done:
                st["done"] = True
                st["solved"] = fb.solved
            elif needs_note:
                nprompt = _render_isolated_note_prompt(fmt, tok, action, fb.observation, effort)
                if _count_prompt_tokens(tok, nprompt) > max_prompt_tokens:
                    entry.note = ""
                    entry.summary = ""
                    entry.note_empty = True
                    entry.extra_llm_calls = 0
                else:
                    pending_notes.append((st, entry, nprompt))

        # Batched isolated model-written notes (NO 120-char truncation fallback!).
        if pending_notes:
            note_outs = cache([p for _, _, p in pending_notes], note_max_tokens, 0.0, 1.0, 0)
            for (_st, entry, _p), (n_raw, n_fin, n_tok) in zip(pending_notes, note_outs):
                note_txt = fmt.answer(n_raw).strip() if n_fin == "stop" else ""
                entry.note = note_txt
                entry.summary = note_txt
                entry.note_tokens = n_tok
                entry.extra_llm_calls = 1
                entry.note_empty = len(note_txt) == 0

        n_solved = sum(1 for st in states if st["solved"])
        n_rem = sum(1 for st in states if not st["done"])
        print(
            f"[E5] [{time.time() - t0:6.0f}s] policy={policy} turn {turn_idx}: "
            f"{len(run_active)} gens in {dt_turn:.1f}s ({len(run_active) / dt_turn:.2f} calls/s, {tok_turn / dt_turn:.1f} tok/s, "
            f"notes={len(pending_notes)}, overflow={overflowed_this_turn}, active_left={n_rem}, solved={n_solved}/{len(states)})",
            flush=True,
        )

    results: list[RealEpisodeResult] = []
    for st in states:
        env = st["env"]
        hist: list[HistoryEntry] = st["history"]
        results.append(
            RealEpisodeResult(
                model_key=model_key,
                benchmark=env.benchmark,
                task_id=env.task_id,
                policy=policy,
                solved=st["solved"],
                natural_ending=st["natural_ending"],
                n_turns=len(hist),
                n_confirming_turns=sum(1 for h in hist if h.outcome_kind == "confirming"),
                n_refuting_turns=sum(1 for h in hist if h.outcome_kind == "refuting"),
                recovered_after_refutation=(st["solved"] if st["saw_refutation"] else None),
                total_think_tokens=sum(h.think_tokens for h in hist),
                total_obs_tokens=sum(h.obs_tokens for h in hist),
                total_note_tokens=sum(h.note_tokens for h in hist),
                extra_llm_calls=sum(h.extra_llm_calls for h in hist),
                submitted=bool(getattr(env, "submitted", True)),
                db_name=str(getattr(env, "db_name", "")),
                hardness=str(getattr(env, "hardness", "")),
                gold_cluster_id=str(getattr(env, "gold_cluster_id", env.task_id)),
                n_empty_notes=sum(1 for h in hist if h.note_empty),
                context_overflow=bool(st["context_overflow"]),
                history=hist,
            )
        )
    return results


def _mock_sql_generate(prompts: list[str], max_tokens: int, temperature: float, top_p: float, seed: int) -> list[tuple[str, str, int]]:
    """Deterministic zero-GPU mock model testing batched InterCode-SQL loop and model-written isolated notes."""
    outs = []
    for p in prompts:
        if "isolated factual note extractor" in p.lower():
            outs.append(("<think>\nExtract table names.\n</think>\nObserved live SQLite schema/rows from tool output.", "stop", 18))
        elif '"status": "ok"' not in p and "Observed live SQLite schema/rows" not in p:
            outs.append(
                (
                    '<think>\nInspect live SQLite tables first.\n</think>\n'
                    '<TOOLCALL>[{"name": "execute_sql", "arguments": {"sql": "SELECT name FROM sqlite_master WHERE type=\'table\';"}}]</TOOLCALL>',
                    "stop",
                    28,
                )
            )
        else:
            outs.append(
                (
                    '<think>\nSubmit final SQL query.\n</think>\n'
                    '<TOOLCALL>[{"name": "submit_sql", "arguments": {"sql": "SELECT 1;"}}]</TOOLCALL>',
                    "stop",
                    24,
                )
            )
    return outs


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 E5 real public InterCode-SQL (Spider) multi-turn runner.")
    ap.add_argument("--model", default="gpt-oss-20b")
    ap.add_argument("--suite", choices=["fixtures", "intercode_sql"], default="intercode_sql")
    ap.add_argument("--policies", nargs="+", default=["keep_all", "strip_all", "keep_remind", "isolated_notes_strip", "error_gated_evict"])
    ap.add_argument("--limit", type=int, default=0, help="Hard cap on total tasks (0 = all).")
    ap.add_argument("--per-db", type=int, default=0, help="Stratified tasks per Spider DB across all 20 DBs (e.g. 1 -> 20 smoke tasks).")
    ap.add_argument("--hardness", nargs="+", default=None, choices=["easy", "medium", "hard", "extra"])
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--note-max-tokens", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--cache-chunk", type=int, default=128)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--min-submitted-pp", type=float, default=0.0, help="Fail with exit 2 if any policy's submitted rate is below this threshold (for smoke gates).")
    ap.add_argument("--min-refuting-turns", type=int, default=0, help="Fail with exit 2 if total refuting turns across smoke run is below this count.")
    ap.add_argument("--offline-dry-run", action="store_true")
    ap.add_argument("--offline-mock", action="store_true", help="Run full batched live codepath with deterministic CPU mock model.")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    spec = validate_model_allowed(a.model)
    for pol in a.policies:
        if pol not in STAGE2_POLICIES:
            raise SystemExit(f"Unknown E5 policy: {pol}")

    envs: list[MultiTurnEnvironment] = (
        build_intercode_sql_suite(limit=a.limit, per_db=a.per_db, hardness=a.hardness, max_turns=a.max_turns)
        if a.suite == "intercode_sql"
        else build_offline_e5_fixture_envs()
    )

    if a.offline_dry_run:
        results = [
            run_benchmark_episode(
                env,
                spec.key,
                pol,
                _mock_offline_agent,
                max_turns=a.max_turns,
                note_fn=(lambda _instr, obs: f"Fact note: {obs[:80]}"),
            )
            for env in envs
            for pol in ("keep_all", "strip_all", "isolated_notes_strip", "error_gated_evict")
        ]
        summary = summarize_e5_results(results)
        if a.suite == "intercode_sql":
            summary["intercode_sql_sha256"] = intercode_sql_fingerprint(limit=a.limit, per_db=a.per_db, hardness=a.hardness)
            summary["provenance"] = intercode_sql_provenance()
        text = json.dumps(summary, indent=2)
        if a.out is not None:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return

    if a.out is None:
        raise SystemExit("--out directory is required for live or --offline-mock E5 run.")
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fmt = get_stage2_format(spec.family)
    if a.offline_mock:
        tok = None
        cache = Stage2Cache(a.out / "cache.jsonl", _mock_sql_generate, chunk=a.cache_chunk, log_prefix="[E5]")
    else:
        engine = Stage2VLLMEngine(spec.key, max_model_len=a.max_model_len, gpu_mem=a.gpu_mem)
        tok = engine.tok
        cache = Stage2Cache(a.out / "cache.jsonl", engine.generate, chunk=a.cache_chunk, log_prefix="[E5]")

    results: list[RealEpisodeResult] = []
    for pol in a.policies:
        pol_res = run_batched_e5_policy(
            envs=envs,
            model_key=spec.key,
            policy=pol,
            fmt=fmt,
            tok=tok,
            cache=cache,
            max_turns=a.max_turns,
            max_tokens=a.max_tokens,
            note_max_tokens=a.note_max_tokens,
            max_model_len=a.max_model_len,
            effort=a.effort,
        )
        results.extend(pol_res)
        # Incremental summary after each policy finishes.
        inc_summary = summarize_e5_results(results)
        inc_summary["model"] = spec.key
        inc_summary["suite"] = a.suite
        inc_summary["n_tasks"] = len(envs)
        inc_summary["per_db"] = a.per_db
        inc_summary["policies_requested"] = list(a.policies)
        inc_summary["policies_completed"] = sorted({r.policy for r in results})
        inc_summary["reused_generations"] = cache.reused
        inc_summary["seconds"] = round(time.time() - t0, 1)
        if a.suite == "intercode_sql":
            inc_summary["intercode_sql_sha256"] = intercode_sql_fingerprint(limit=a.limit, per_db=a.per_db, hardness=a.hardness)
            inc_summary["provenance"] = intercode_sql_provenance()
        (a.out / "e5_summary.json").write_text(json.dumps(inc_summary, indent=2) + "\n", encoding="utf-8")

    ep_path = a.out / "e5_episodes.jsonl.gz"
    tmp_ep = ep_path.with_suffix(".tmp")
    with gzip.open(tmp_ep, "wt", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    tmp_ep.rename(ep_path)

    summary = summarize_e5_results(results)
    summary["model"] = spec.key
    summary["suite"] = a.suite
    summary["n_tasks"] = len(envs)
    summary["per_db"] = a.per_db
    summary["policies_requested"] = list(a.policies)
    summary["policies_completed"] = sorted({r.policy for r in results})
    summary["reused_generations"] = cache.reused
    summary["seconds"] = round(time.time() - t0, 1)
    if a.suite == "intercode_sql":
        summary["intercode_sql_sha256"] = intercode_sql_fingerprint(limit=a.limit, per_db=a.per_db, hardness=a.hardness)
        summary["provenance"] = intercode_sql_provenance()
    (a.out / "e5_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Smoke gate checks (when requested): verify submission health and non-zero refuting-turn signal.
    total_ref = sum(int(c.get("total_refuting_turns", 0)) for c in summary["cells"])
    total_eps_with_ref = sum(int(c.get("n_with_refutation", 0)) for c in summary["cells"])
    for c in summary["cells"]:
        print(
            f"[E5] SUMMARY policy={c['policy']} n={c['n']} solve={c['solve_rate']*100:.1f}% "
            f"sub={c['submitted_rate']*100:.1f}% nat={c['natural_ending_rate']*100:.1f}% "
            f"ref_eps={c['n_with_refutation']} ref_turns={c['total_refuting_turns']} "
            f"empty_notes={c['n_empty_notes']} ({c['empty_note_rate']*100:.1f}%) "
            f"overflow={c['n_context_overflow']} ({c['context_overflow_rate']*100:.1f}%)",
            flush=True,
        )
    if a.min_submitted_pp > 0.0:
        for c in summary["cells"]:
            if c["submitted_rate"] * 100.0 < a.min_submitted_pp:
                print(
                    f"[E5] FAIL_SMOKE_GATE policy={c['policy']} submitted={c['submitted_rate']*100:.1f}% < {a.min_submitted_pp:.1f}%",
                    flush=True,
                )
                raise SystemExit(2)
    if a.min_refuting_turns > 0 and total_ref < a.min_refuting_turns:
        print(
            f"[E5] FAIL_SMOKE_GATE total_refuting_turns={total_ref} (eps_with_ref={total_eps_with_ref}) < {a.min_refuting_turns}",
            flush=True,
        )
        raise SystemExit(2)
    print(f"DONE E5 {spec.key} ({a.suite}, n_tasks={len(envs)}, ref_turns={total_ref}) in {summary['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
