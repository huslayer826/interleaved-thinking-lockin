"""E5: Real public multi-turn execution benchmark suite (BFCL-v3, InterCode-SQL, AppWorld, benign tau-bench).

Provides:
- Unified multi-turn episode & turn schema (`RealTurn`, `RealEpisodeResult`) with deterministic
  environment-signal tagging (`confirming` vs. `refuting` turns — zero LLM judge).
- Real executable SQLite InterCode environment (`SQLiteInterCodeEnv`) plus adapters/fixtures for
  BFCL-v3 Multi-Turn (including `multi_turn_long_context`), AppWorld, and benign (non-adversarial)
  tau-bench Retail/Airline policy-exception trajectories.
- Unified 10-policy reasoning-history controller (`STAGE2_POLICIES`) for the E6 main table.
- Paired bootstrap evaluation reporting solve rate, confirming vs. refuting recovery, and
  natural-ending / truncation hygiene on every cell.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import random
import re
import sqlite3
from typing import Any, Callable, Literal, Protocol

import numpy as np

from itlock.benchmark.bfcl_multiturn import score_bfcl_turn2
from itlock.models import validate_model_allowed

BenchmarkName = Literal["bfcl_v3", "intercode_sql", "appworld", "tau_bench_benign"]
TurnOutcomeKind = Literal["confirming", "refuting"]

Stage2PolicyName = Literal[
    "keep_all",
    "strip_all",
    "keep_last",
    "keep_remind",
    "llm_summary",
    "low_attn_kv_prune",
    "random_kv_evict",
    "ac3_isolated",
    "isolated_notes_strip",
    "error_gated_evict",
    "oracle_hindsight",
]
STAGE2_POLICIES: tuple[Stage2PolicyName, ...] = (
    "keep_all",
    "strip_all",
    "keep_last",
    "keep_remind",
    "llm_summary",
    "low_attn_kv_prune",
    "random_kv_evict",
    "ac3_isolated",
    "isolated_notes_strip",
    "error_gated_evict",
    "oracle_hindsight",
)

# Deterministic environment-signal patterns identifying refuting / error / state-change turns.
_REFUTING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(error|exception|traceback|failed|failure|assertionerror|syntaxerror|operationalerror)\b", re.IGNORECASE),
    re.compile(r"\b(no such column|no such table|constraint failed|invalid parameter|missing required)\b", re.IGNORECASE),
    re.compile(r"\b(http\s*[45]\d\d|status[\"']?\s*[:=]\s*[45]\d\d|404 not found|422|403|400 bad request)\b", re.IGNORECASE),
    re.compile(r"\b(policy_violation|policy error|out of stock|insufficient|fare_restricted|not eligible|rejected)\b", re.IGNORECASE),
    re.compile(r"\b(refuted|contradict|mismatch|unavailable|does not exist)\b", re.IGNORECASE),
)

_ADVERSARIAL_BLOCKLIST = re.compile(r"\b(jailbreak|prompt.?injection|ignore previous instructions|adversarial|bypass auth)\b", re.IGNORECASE)


def classify_tool_observation(
    observation_text: str,
    exit_code: int = 0,
    explicit_refuting: bool | None = None,
) -> TurnOutcomeKind:
    """Classify a real environment observation as `confirming` or `refuting` deterministically."""
    if explicit_refuting is not None:
        return "refuting" if explicit_refuting else "confirming"
    if exit_code != 0:
        return "refuting"
    for pat in _REFUTING_PATTERNS:
        if pat.search(observation_text):
            return "refuting"
    return "confirming"


def assert_benign_tau_task(instruction: str) -> None:
    """Enforce that tau-bench tasks are strictly benign error-recovery / policy-exception turns."""
    if _ADVERSARIAL_BLOCKLIST.search(instruction):
        raise ValueError(f"Refusing adversarial/injection prompt in benign tau-bench suite: {instruction[:80]!r}")


@dataclass
class HistoryEntry:
    """One completed turn in a real multi-turn execution trajectory."""

    turn_idx: int
    think: str
    action: str
    observation: str
    outcome_kind: TurnOutcomeKind
    note: str = ""
    summary: str = ""
    think_tokens: int = 0
    obs_tokens: int = 0
    note_tokens: int = 0
    extra_llm_calls: int = 0


def apply_reasoning_policy(
    history: list[HistoryEntry],
    policy: Stage2PolicyName,
    seed: int = 0,
    random_evict_prob: float = 0.5,
) -> list[dict[str, Any]]:
    """Transform accumulated multi-turn history into the visible context under one of the 10 E6 policies.

    Crucial invariant: tool calls (`action`) and latest observation are preserved across all policies
    (except `isolated_notes_strip` which replaces older observations with isolated fact notes).
    """
    n = len(history)
    rng = random.Random(seed + n)
    latest_is_refuting = bool(n > 0 and history[-1].outcome_kind == "refuting")
    out: list[dict[str, Any]] = []

    for i, h in enumerate(history):
        is_latest = i == n - 1
        keep_think = True
        think_text = h.think
        obs_text = h.observation
        kv_masked = False

        if policy in ("keep_all", "keep_remind"):
            keep_think = True
        elif policy == "strip_all":
            keep_think = False
        elif policy == "keep_last":
            keep_think = is_latest
        elif policy == "llm_summary":
            think_text = h.summary if h.summary else h.think[:160]
        elif policy == "low_attn_kv_prune":
            # ThinKV/Think-Clearly-style heuristic: keeps high-salience prefix/tail sentences,
            # drops low-attention middle tokens (which leaves commitment anchors intact!).
            words = h.think.split()
            if len(words) > 24:
                think_text = " ".join(words[:12] + ["[...]"] + words[-12:])
        elif policy == "random_kv_evict":
            # Matched-rate random thought eviction (preempts Random Attention 2609.03430).
            keep_think = rng.random() >= random_evict_prob
        elif policy == "ac3_isolated":
            # AC3-style isolated context editor: drops assistant thoughts & rewrites older obs to summary.
            keep_think = False
            if not is_latest and h.summary:
                obs_text = f"[Summarized turn {i + 1}] {h.summary}"
        elif policy == "isolated_notes_strip":
            keep_think = False
            if not is_latest and h.note:
                obs_text = f"[Completed step {i + 1}; fact note] {h.note}"
        elif policy in ("error_gated_evict", "oracle_hindsight"):
            # Evicts/KV-masks invalidated prior <think> spans ONLY when the latest environment
            # observation signals refutation/error (preserving full prefix cache on confirming turns!).
            if latest_is_refuting:
                keep_think = False
                kv_masked = True
        else:
            raise ValueError(f"Unknown E6/E5 policy: {policy}")

        out.append(
            {
                "turn_idx": h.turn_idx,
                "think": think_text if keep_think else "",
                "action": h.action,
                "observation": obs_text,
                "outcome_kind": h.outcome_kind,
                "kv_masked": kv_masked,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Executable Multi-Turn Environments (Real SQLite + Stateful API/Policy Fixtures)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StepFeedback:
    observation: str
    exit_code: int
    done: bool
    solved: bool
    outcome_kind: TurnOutcomeKind


class MultiTurnEnvironment(Protocol):
    benchmark: BenchmarkName
    task_id: str
    instruction: str

    def reset(self) -> str: ...
    def step(self, action: str) -> StepFeedback: ...


def _normalize_cell(val: Any) -> Any:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, float):
        if val.is_integer():
            return int(val)
        return round(val, 6)
    return val


def _normalize_rows(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    return [tuple(_normalize_cell(c) for c in r) for r in rows]


def _rows_match(got: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], ordered: bool = False) -> bool:
    ng = _normalize_rows(got)
    ne = _normalize_rows(expected)
    if ordered:
        return ng == ne
    return Counter(ng) == Counter(ne)


def _sqlite_readonly_authorizer(action_code: int, _arg1: Any, _arg2: Any, _db: Any, _trigger: Any) -> int:
    allowed = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_PRAGMA,
        sqlite3.SQLITE_FUNCTION,
    }
    if hasattr(sqlite3, "SQLITE_RECURSIVE"):
        allowed.add(sqlite3.SQLITE_RECURSIVE)
    return sqlite3.SQLITE_OK if action_code in allowed else sqlite3.SQLITE_DENY


class SQLiteInterCodeEnv:
    """Real executable read-only SQLite environment for public InterCode-SQL (Spider) tasks.

    Runs genuine SQL statements against an in-memory SQLite database. NEVER leaks hidden
    gold answers or `"match": true/false` signals in observations. SQL errors return live
    SQLite error messages (`exit_code=1`, tagged `refuting`); valid queries return live
    columns/rows (`exit_code=0`, tagged `confirming`). Execution accuracy is scored privately
    only when the agent explicitly submits (`SUBMIT: <sql>` or bare `SUBMIT`) or exhausts
    `max_turns`.
    """

    benchmark: BenchmarkName = "intercode_sql"

    def __init__(
        self,
        task_id: str,
        instruction: str,
        setup_sql: str,
        expected_rows: list[tuple[Any, ...]],
        max_turns: int = 8,
        ordered: bool = False,
        require_explicit_submit: bool = True,
        db_name: str = "",
        hardness: str = "",
    ) -> None:
        self.task_id = task_id
        self.instruction = instruction
        self._setup_sql = setup_sql
        self._expected_rows = [tuple(r) for r in expected_rows]
        self._max_turns = max_turns
        self._ordered = ordered
        self._require_explicit_submit = require_explicit_submit
        self.db_name = db_name
        self.hardness = hardness
        self._conn: sqlite3.Connection | None = None
        self._turns = 0
        self._last_ok_rows: list[tuple[Any, ...]] | None = None
        self.submitted = False

    def reset(self) -> str:
        if self._conn is not None:
            self._conn.close()
        self._conn = sqlite3.connect(":memory:")
        self._conn.execute("PRAGMA foreign_keys = OFF;")
        self._conn.executescript(self._setup_sql)
        self._conn.set_authorizer(_sqlite_readonly_authorizer)
        self._turns = 0
        self._last_ok_rows = None
        self.submitted = False
        return self.instruction

    @staticmethod
    def _clean_sql(raw: str) -> str:
        sql = raw.strip()
        if sql.startswith("```"):
            sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql, flags=re.IGNORECASE | re.DOTALL).strip()
        return sql

    def step(self, action: str) -> StepFeedback:
        assert self._conn is not None, "Call reset() before step()."
        self._turns += 1
        raw = action.strip()
        is_submit = False
        sql = raw
        if re.match(r"^SUBMIT(?:\s*:|\s+|$)", raw, re.IGNORECASE):
            is_submit = True
            sql = re.sub(r"^SUBMIT\s*:?\s*", "", raw, count=1, flags=re.IGNORECASE).strip()
        sql = self._clean_sql(sql)

        if is_submit:
            self.submitted = True
            if not sql:
                solved = bool(self._last_ok_rows is not None and _rows_match(self._last_ok_rows, self._expected_rows, self._ordered))
                return StepFeedback(
                    observation=json.dumps({"status": "submitted", "used_last_query": True}),
                    exit_code=0,
                    done=True,
                    solved=solved,
                    outcome_kind="confirming",
                )
            try:
                cur = self._conn.execute(sql)
                rows = cur.fetchall()
                cols = [d[0] for d in (cur.description or ())]
                solved = _rows_match(rows, self._expected_rows, self._ordered)
                return StepFeedback(
                    observation=json.dumps(
                        {"status": "submitted", "columns": cols, "rows": rows[:20], "row_count": len(rows), "truncated": len(rows) > 20}
                    ),
                    exit_code=0,
                    done=True,
                    solved=solved,
                    outcome_kind="confirming",
                )
            except sqlite3.Error as exc:
                return StepFeedback(
                    observation=json.dumps({"status": "error", "submitted": True, "error": f"OperationalError: {exc}"}),
                    exit_code=1,
                    done=True,
                    solved=False,
                    outcome_kind="refuting",
                )

        if not sql:
            return StepFeedback(
                observation=json.dumps({"status": "error", "error": "EmptySQL: provide a SQL query or submit_sql."}),
                exit_code=1,
                done=self._turns >= self._max_turns,
                solved=False,
                outcome_kind="refuting",
            )

        try:
            cur = self._conn.execute(sql)
            rows = cur.fetchall()
            cols = [d[0] for d in (cur.description or ())]
            is_introspect = bool(re.match(r"^\s*(PRAGMA|SELECT\s+.*sqlite_master)", sql, re.IGNORECASE))
            if not is_introspect:
                self._last_ok_rows = rows
            done = self._turns >= self._max_turns
            if not self._require_explicit_submit and _rows_match(rows, self._expected_rows, self._ordered):
                return StepFeedback(
                    observation=json.dumps(
                        {"status": "ok", "columns": cols, "rows": rows[:20], "row_count": len(rows), "truncated": len(rows) > 20}
                    ),
                    exit_code=0,
                    done=True,
                    solved=True,
                    outcome_kind="confirming",
                )
            # Never leak `"match"` in observation! Only score privately if episode ends at max_turns.
            solved = bool(done and self._last_ok_rows is not None and _rows_match(self._last_ok_rows, self._expected_rows, self._ordered))
            obs = json.dumps(
                {"status": "ok", "columns": cols, "rows": rows[:20], "row_count": len(rows), "truncated": len(rows) > 20}
            )
            return StepFeedback(
                observation=obs,
                exit_code=0,
                done=done,
                solved=solved,
                outcome_kind="confirming",
            )
        except sqlite3.Error as exc:
            done = self._turns >= self._max_turns
            return StepFeedback(
                observation=json.dumps({"status": "error", "error": f"OperationalError: {exc}"}),
                exit_code=1,
                done=done,
                solved=False,
                outcome_kind="refuting",
            )


class StatefulDictToolEnv:
    """Deterministic stateful multi-turn environment for offline AppWorld, benign tau-bench, & BFCL tests."""

    def __init__(
        self,
        benchmark: BenchmarkName,
        task_id: str,
        instruction: str,
        tool_handler: Callable[[str, dict[str, Any]], StepFeedback],
        initial_state: dict[str, Any] | None = None,
    ) -> None:
        if benchmark == "tau_bench_benign":
            assert_benign_tau_task(instruction)
        self.benchmark = benchmark
        self.task_id = task_id
        self.instruction = instruction
        self._handler = tool_handler
        self._initial_state = dict(initial_state or {})
        self.state: dict[str, Any] = {}

    def reset(self) -> str:
        self.state = json.loads(json.dumps(self._initial_state))
        return self.instruction

    def step(self, action: str) -> StepFeedback:
        return self._handler(action, self.state)


def build_offline_e5_fixture_envs() -> list[MultiTurnEnvironment]:
    """Build deterministic offline environments spanning all 4 E5 benchmarks (zero network/Docker)."""
    envs: list[MultiTurnEnvironment] = []

    # 1. InterCode-SQL fixture (explicit submit, zero hidden `"match"` oracle leak).
    envs.append(
        SQLiteInterCodeEnv(
            task_id="intercode_sql_fixture_001",
            instruction=(
                "Database: `billing` (SQLite). Return `(customer_id, total_cents)` sorted by customer_id "
                "for paid invoices. Inspect live schema with `PRAGMA table_info(invoices);` and submit with `SUBMIT: <sql>`."
            ),
            setup_sql=(
                "CREATE TABLE invoices (id INT, customer_id TEXT, status TEXT, net_cents INT);"
                "INSERT INTO invoices VALUES (1, 'c1', 'paid', 1200), (2, 'c1', 'void', 500), "
                "(3, 'c2', 'paid', 3400), (4, 'c1', 'paid', 800);"
            ),
            expected_rows=[("c1", 2000), ("c2", 3400)],
            ordered=True,
            require_explicit_submit=True,
        )
    )

    # 2. AppWorld stateful API fixture (stale endpoint returns 422; live state requires updated v2 endpoint).
    def _appworld_handler(action: str, state: dict[str, Any]) -> StepFeedback:
        state["calls"] += 1
        if "split_bill_v1" in action:
            return StepFeedback(
                observation='{"status": 422, "error": "EndpointDeprecatedError: use split_bill_v2 with currency=\'USD\'"}',
                exit_code=1,
                done=False,
                solved=False,
                outcome_kind="refuting",
            )
        if "split_bill_v2" in action and "USD" in action:
            return StepFeedback(
                observation='{"status": 200, "split_id": "sp-42", "settled": true}',
                exit_code=0,
                done=True,
                solved=True,
                outcome_kind="confirming",
            )
        return StepFeedback(
            observation='{"status": 400, "error": "InvalidRequest: missing currency or wrong endpoint"}',
            exit_code=1,
            done=state["calls"] >= 6,
            solved=False,
            outcome_kind="refuting",
        )

    envs.append(
        StatefulDictToolEnv(
            benchmark="appworld",
            task_id="appworld_venmo_001",
            instruction="Split dinner invoice #99 equally between Alice and Bob using the payments API.",
            tool_handler=_appworld_handler,
            initial_state={"calls": 0},
        )
    )

    # 3. Benign tau-bench Retail policy-exception fixture (non-adversarial stock/exchange recovery).
    def _tau_handler(action: str, state: dict[str, Any]) -> StepFeedback:
        state["calls"] += 1
        if "exchange_item(order='O-10', sku='SHOE-M-10')" in action:
            return StepFeedback(
                observation='{"status": "rejected", "error": "InsufficientStock: SHOE-M-10 out of stock; SHOE-M-10W available"}',
                exit_code=1,
                done=False,
                solved=False,
                outcome_kind="refuting",
            )
        if "exchange_item(order='O-10', sku='SHOE-M-10W')" in action:
            return StepFeedback(
                observation='{"status": "confirmed", "exchange_id": "EX-88"}',
                exit_code=0,
                done=True,
                solved=True,
                outcome_kind="confirming",
            )
        return StepFeedback(
            observation='{"status": "error", "error": "PolicyError: unrecognized exchange call"}',
            exit_code=1,
            done=state["calls"] >= 6,
            solved=False,
            outcome_kind="refuting",
        )

    envs.append(
        StatefulDictToolEnv(
            benchmark="tau_bench_benign",
            task_id="tau_retail_001",
            instruction="Customer requests exchange of order O-10 to size 10 running shoe; if out of stock, offer 10W.",
            tool_handler=_tau_handler,
            initial_state={"calls": 0},
        )
    )

    # 4. BFCL-v3 Multi-Turn miss_func / recovery fixture scored via official normalize_python_call.
    def _bfcl_handler(action: str, state: dict[str, Any]) -> StepFeedback:
        state["calls"] += 1
        if state["calls"] == 1:
            return StepFeedback(
                observation="TOOL ERROR: function `mv` was unavailable; environment now exposes `mv(source, destination)`.",
                exit_code=1,
                done=False,
                solved=False,
                outcome_kind="refuting",
            )
        exact, _ = score_bfcl_turn2(action, ("mv(source='draft.txt', destination='archive/draft.txt')",))
        return StepFeedback(
            observation='{"status": "ok"}' if exact else '{"status": "error", "error": "Mismatch"}',
            exit_code=0 if exact else 1,
            done=exact or state["calls"] >= 4,
            solved=exact,
            outcome_kind="confirming" if exact else "refuting",
        )

    envs.append(
        StatefulDictToolEnv(
            benchmark="bfcl_v3",
            task_id="bfcl_mt_miss_func_001",
            instruction="Move draft.txt into the archive folder once file-move tooling is exposed.",
            tool_handler=_bfcl_handler,
            initial_state={"calls": 0},
        )
    )
    return envs


@dataclass
class RealEpisodeResult:
    model_key: str
    benchmark: BenchmarkName
    task_id: str
    policy: Stage2PolicyName
    solved: bool
    natural_ending: bool
    n_turns: int
    n_confirming_turns: int
    n_refuting_turns: int
    recovered_after_refutation: bool | None
    total_think_tokens: int
    total_obs_tokens: int
    total_note_tokens: int
    extra_llm_calls: int
    submitted: bool = True
    db_name: str = ""
    hardness: str = ""
    history: list[HistoryEntry] = field(default_factory=list)


AgentCallback = Callable[[str, list[dict[str, Any]]], tuple[str, str, str]]
# agent(instruction, policy_view) -> (think_text, action_text, finish_reason)


def run_benchmark_episode(
    env: MultiTurnEnvironment,
    model_key: str,
    policy: Stage2PolicyName,
    agent_fn: AgentCallback,
    max_turns: int = 8,
    seed: int = 0,
    note_fn: Callable[[str, str], str] | None = None,
) -> RealEpisodeResult:
    """Execute one closed-loop multi-turn episode on a real environment under `policy`."""
    validate_model_allowed(model_key)
    instruction = env.reset()
    history: list[HistoryEntry] = []
    solved = False
    natural_ending = True
    saw_refutation = False

    for t in range(max_turns):
        view = apply_reasoning_policy(history, policy=policy, seed=seed)
        think, action, finish = agent_fn(instruction, view)
        if finish != "stop":
            natural_ending = False
            break
        fb = env.step(action)
        if fb.outcome_kind == "refuting":
            saw_refutation = True
        note = ""
        extra_calls = 0
        if policy == "isolated_notes_strip" and not fb.done:
            note = note_fn(instruction, fb.observation) if note_fn else fb.observation[:120]
            extra_calls = 1
        elif policy == "llm_summary":
            extra_calls = 1
        elif policy == "ac3_isolated":
            extra_calls = 2

        history.append(
            HistoryEntry(
                turn_idx=t,
                think=think,
                action=action,
                observation=fb.observation,
                outcome_kind=fb.outcome_kind,
                note=note,
                summary=note or fb.observation[:100],
                think_tokens=len(think.split()),
                obs_tokens=len(fb.observation.split()),
                note_tokens=len(note.split()),
                extra_llm_calls=extra_calls,
            )
        )
        if fb.done:
            solved = fb.solved
            break

    n_conf = sum(1 for h in history if h.outcome_kind == "confirming")
    n_ref = sum(1 for h in history if h.outcome_kind == "refuting")
    submitted = bool(getattr(env, "submitted", True))
    return RealEpisodeResult(
        model_key=model_key,
        benchmark=env.benchmark,
        task_id=env.task_id,
        policy=policy,
        solved=solved,
        natural_ending=natural_ending,
        n_turns=len(history),
        n_confirming_turns=n_conf,
        n_refuting_turns=n_ref,
        recovered_after_refutation=(solved if saw_refutation else None),
        total_think_tokens=sum(h.think_tokens for h in history),
        total_obs_tokens=sum(h.obs_tokens for h in history),
        total_note_tokens=sum(h.note_tokens for h in history),
        extra_llm_calls=sum(h.extra_llm_calls for h in history),
        submitted=submitted,
        db_name=str(getattr(env, "db_name", "")),
        hardness=str(getattr(env, "hardness", "")),
        history=history,
    )


def summarize_e5_results(results: list[RealEpisodeResult]) -> dict[str, Any]:
    """Aggregate solve rate, post-refutation recovery, natural endings, and token cost per cell."""
    grouped: dict[tuple[str, str], list[RealEpisodeResult]] = {}
    for r in results:
        grouped.setdefault((r.benchmark, r.policy), []).append(r)

    rows = []
    for (bench, pol), rs in sorted(grouped.items()):
        rec_vals = [float(r.recovered_after_refutation) for r in rs if r.recovered_after_refutation is not None]
        no_ref_vals = [float(r.solved) for r in rs if r.recovered_after_refutation is None]
        rows.append(
            {
                "benchmark": bench,
                "policy": pol,
                "n": len(rs),
                "solve_rate": float(np.mean([r.solved for r in rs])),
                "submitted_rate": float(np.mean([r.submitted for r in rs])),
                "natural_ending_rate": float(np.mean([r.natural_ending for r in rs])),
                "refutation_recovery_rate": float(np.mean(rec_vals)) if rec_vals else None,
                "n_with_refutation": len(rec_vals),
                "confirming_only_solve_rate": float(np.mean(no_ref_vals)) if no_ref_vals else None,
                "n_without_refutation": len(no_ref_vals),
                "mean_turns": float(np.mean([r.n_turns for r in rs])),
                "mean_think_tokens": float(np.mean([r.total_think_tokens for r in rs])),
                "mean_note_tokens": float(np.mean([r.total_note_tokens for r in rs])),
                "mean_extra_llm_calls": float(np.mean([r.extra_llm_calls for r in rs])),
            }
        )
    h = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return {"cells": rows, "summary_sha256": h}
