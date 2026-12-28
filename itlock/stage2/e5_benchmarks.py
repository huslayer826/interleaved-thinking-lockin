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
import time
from typing import Any, Callable, Literal, Protocol

import numpy as np

from itlock.benchmark.bfcl_multiturn import score_bfcl_turn2
from itlock.crossover.analysis import cluster_ci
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
    re.compile(r'"empty_result"\s*:\s*true', re.IGNORECASE),
    re.compile(r"\b(QueryTimeoutError|RowLimitExceeded|InvalidEncodingError)\b", re.IGNORECASE),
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
    note_empty: bool = False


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


def _sanitize_str(text: str) -> str:
    """Replace lone UTF-16 surrogates so JSON/UTF-8 serialization and SQLite binding never crash."""
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-8", errors="replace").decode("utf-8")


def _json_safe_cell(val: Any, max_cell_chars: int = 200) -> tuple[Any, bool]:
    if isinstance(val, (bytes, bytearray, memoryview)):
        raw = bytes(val)
        return f"<BLOB:{len(raw)}B:{raw[:16].hex()}>", len(raw) > 16
    if isinstance(val, str):
        s = _sanitize_str(val)
        if len(s) > max_cell_chars:
            return f"{s[:max_cell_chars]}... [truncated {len(s) - max_cell_chars} chars]", True
        return s, False
    return val, False


def _json_safe_rows(rows: list[tuple[Any, ...]], max_cell_chars: int = 200) -> tuple[list[list[Any]], bool]:
    any_trunc = False
    out: list[list[Any]] = []
    for r in rows:
        row_out = []
        for c in r:
            v, tr = _json_safe_cell(c, max_cell_chars=max_cell_chars)
            if tr:
                any_trunc = True
            row_out.append(v)
        out.append(row_out)
    return out, any_trunc


def _normalize_cell(val: Any) -> Any:
    if isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val)
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, float):
        if val.is_integer():
            return int(val)
        return round(val, 6)
    if isinstance(val, str):
        return _sanitize_str(val)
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

    Safety & scientific guarantees:
    - Enforces a hard per-query wall-clock timeout via `sqlite3.Connection.set_progress_handler`
      (`query_timeout_sec`, default 2.0s) so runaway Cartesian joins or endless `WITH RECURSIVE`
      CTEs cannot stall a batch.
    - Caps fetched rows via `cur.fetchmany(row_cap + 1)` (`row_cap`, default 5,000, above the
      1,860-row maximum across all non-empty Spider dev gold queries) so runaway queries cannot
      exhaust RAM.
    - Sanitizes BLOB cells and lone UTF-16 surrogates so neither SQLite nor `json.dumps` can crash.
    - NEVER leaks hidden gold answers or `"match": true/false` in observations.
    - Tags SQL errors, timeouts, row-cap errors, and empty non-introspection SELECT results as
      `refuting` (matching `docs/stage2_prereg.md`).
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
        gold_cluster_id: str = "",
        query_timeout_sec: float = 2.0,
        row_cap: int = 5000,
        max_cell_chars: int = 200,
        max_obs_chars: int = 2400,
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
        self.gold_cluster_id = gold_cluster_id or task_id
        self._query_timeout_sec = query_timeout_sec
        self._row_cap = row_cap
        self._max_cell_chars = max_cell_chars
        self._max_obs_chars = max_obs_chars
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

    def _exec_bounded(self, sql: str) -> tuple[list[str], list[tuple[Any, ...]]]:
        """Execute SQL with hard progress-handler timeout and bounded `fetchmany(row_cap + 1)`."""
        assert self._conn is not None
        try:
            sql.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("InvalidEncodingError: query contains invalid Unicode surrogate characters.") from exc

        deadline = time.monotonic() + self._query_timeout_sec
        timed_out = False

        def _progress() -> int:
            nonlocal timed_out
            if time.monotonic() > deadline:
                timed_out = True
                return 1
            return 0

        self._conn.set_progress_handler(_progress, 1000)
        try:
            cur = self._conn.execute(sql)
            cols = [_sanitize_str(str(d[0])) for d in (cur.description or ())]
            rows = cur.fetchmany(self._row_cap + 1)
        except sqlite3.OperationalError as exc:
            if timed_out or "interrupted" in str(exc).lower():
                raise TimeoutError(
                    f"QueryTimeoutError: query exceeded {self._query_timeout_sec:.1f}s limit; "
                    "check join conditions or recursion bounds."
                ) from exc
            raise
        finally:
            self._conn.set_progress_handler(None, 0)

        if len(rows) > self._row_cap:
            raise OverflowError(
                f"RowLimitExceeded: query returned >{self._row_cap} rows; add WHERE, GROUP BY, or LIMIT."
            )
        return cols, rows

    def _format_obs(self, status: str, cols: list[str], rows: list[tuple[Any, ...]], is_empty: bool) -> str:
        """Serialize SQLite rows with per-cell and whole-observation length caps (always valid JSON)."""
        safe_rows, cell_trunc = _json_safe_rows(rows[:20], max_cell_chars=self._max_cell_chars)
        truncated = (len(rows) > 20) or cell_trunc
        payload: dict[str, Any] = {
            "status": status,
            "columns": cols[:32],
            "rows": safe_rows,
            "row_count": len(rows),
            "empty_result": is_empty,
            "truncated": truncated or (len(cols) > 32),
        }
        obs = json.dumps(payload, ensure_ascii=False)
        if len(obs) <= self._max_obs_chars:
            return obs
        # Trim rows from the tail until within max_obs_chars.
        payload["truncated"] = True
        while payload["rows"] and len(obs) > self._max_obs_chars:
            payload["rows"] = payload["rows"][:-1]
            obs = json.dumps(payload, ensure_ascii=False)
        if len(obs) <= self._max_obs_chars:
            return obs
        # Extreme wide-column fallback: cap preview cleanly within max_obs_chars.
        preview_budget = max(120, self._max_obs_chars - 220)
        compact = {
            "status": status,
            "columns": cols[:10],
            "row_count": len(rows),
            "empty_result": is_empty,
            "truncated": True,
            "note": f"Output exceeded {self._max_obs_chars} chars and was truncated.",
            "preview": obs[:preview_budget] + "... [truncated]",
        }
        return json.dumps(compact, ensure_ascii=False)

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
                cols, rows = self._exec_bounded(sql)
                solved = _rows_match(rows, self._expected_rows, self._ordered)
                return StepFeedback(
                    observation=self._format_obs("submitted", cols, rows, len(rows) == 0),
                    exit_code=0,
                    done=True,
                    solved=solved,
                    outcome_kind="refuting" if len(rows) == 0 else "confirming",
                )
            except (sqlite3.Error, TimeoutError, OverflowError, ValueError) as exc:
                err_msg = _sanitize_str(str(exc))
                if isinstance(exc, sqlite3.Error):
                    err_msg = f"OperationalError: {err_msg}"
                return StepFeedback(
                    observation=json.dumps({"status": "error", "submitted": True, "error": err_msg}, ensure_ascii=False),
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
            cols, rows = self._exec_bounded(sql)
            is_introspect = bool(re.match(r"^\s*(PRAGMA|SELECT\s+.*sqlite_master)", sql, re.IGNORECASE))
            if not is_introspect:
                self._last_ok_rows = rows
            done = self._turns >= self._max_turns
            is_empty = (not is_introspect) and (len(rows) == 0)
            outcome: TurnOutcomeKind = "refuting" if is_empty else "confirming"
            if not self._require_explicit_submit and _rows_match(rows, self._expected_rows, self._ordered):
                return StepFeedback(
                    observation=self._format_obs("ok", cols, rows, is_empty),
                    exit_code=0,
                    done=True,
                    solved=True,
                    outcome_kind=outcome,
                )
            # Never leak `"match"` in observation! Only score privately if episode ends at max_turns.
            solved = bool(done and self._last_ok_rows is not None and _rows_match(self._last_ok_rows, self._expected_rows, self._ordered))
            obs = self._format_obs("ok", cols, rows, is_empty)
            return StepFeedback(
                observation=obs,
                exit_code=0,
                done=done,
                solved=solved,
                outcome_kind=outcome,
            )
        except (sqlite3.Error, TimeoutError, OverflowError, ValueError) as exc:
            done = self._turns >= self._max_turns
            err_msg = _sanitize_str(str(exc))
            if isinstance(exc, sqlite3.Error):
                err_msg = f"OperationalError: {err_msg}"
            return StepFeedback(
                observation=json.dumps({"status": "error", "error": err_msg}, ensure_ascii=False),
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
    gold_cluster_id: str = ""
    n_empty_notes: int = 0
    context_overflow: bool = False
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
        gold_cluster_id=str(getattr(env, "gold_cluster_id", env.task_id)),
        n_empty_notes=sum(1 for h in history if h.note_empty),
        history=history,
    )


def _e5_pair_ci(
    rows_a: list[RealEpisodeResult],
    rows_b: list[RealEpisodeResult],
    cluster_attr: str = "gold_cluster_id",
) -> dict[str, Any]:
    map_a = {r.task_id: (float(r.solved), str(getattr(r, cluster_attr, "") or r.task_id)) for r in rows_a}
    map_b = {r.task_id: float(r.solved) for r in rows_b}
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


def summarize_e5_results(results: list[RealEpisodeResult]) -> dict[str, Any]:
    """Aggregate solve rate, post-refutation recovery, natural endings, empty notes, and clustered CIs."""
    grouped: dict[tuple[str, str], list[RealEpisodeResult]] = {}
    for r in results:
        grouped.setdefault((r.benchmark, r.policy), []).append(r)

    rows = []
    for (bench, pol), rs in sorted(grouped.items()):
        rec_rs = [r for r in rs if r.recovered_after_refutation is not None]
        no_ref_rs = [r for r in rs if r.recovered_after_refutation is None]
        gold_clusters = [r.gold_cluster_id or r.task_id for r in rs]
        db_clusters = [r.db_name or r.task_id for r in rs]
        solve_vals = np.asarray([float(r.solved) for r in rs], dtype=np.float64)
        s_ci_gold = cluster_ci(solve_vals, gold_clusters)
        s_ci_db = cluster_ci(solve_vals, db_clusters)
        rec_ci_gold = None
        if rec_rs:
            rc = cluster_ci(
                np.asarray([float(r.recovered_after_refutation) for r in rec_rs], dtype=np.float64),
                [r.gold_cluster_id or r.task_id for r in rec_rs],
            )
            rec_ci_gold = [round(rc["lo"] * 100.0, 2), round(rc["hi"] * 100.0, 2)]
        total_note_calls = sum(r.extra_llm_calls for r in rs)
        total_empty_notes = sum(r.n_empty_notes for r in rs)
        rows.append(
            {
                "benchmark": bench,
                "policy": pol,
                "n": len(rs),
                "n_unique_gold_clusters": len(set(gold_clusters)),
                "n_databases": len({r.db_name for r in rs if r.db_name}),
                "solve_rate": float(np.mean(solve_vals)),
                "solve_ci_gold_pp": [round(s_ci_gold["lo"] * 100.0, 2), round(s_ci_gold["hi"] * 100.0, 2)],
                "solve_ci_db_pp": [round(s_ci_db["lo"] * 100.0, 2), round(s_ci_db["hi"] * 100.0, 2)],
                "submitted_rate": float(np.mean([r.submitted for r in rs])),
                "natural_ending_rate": float(np.mean([r.natural_ending for r in rs])),
                "refutation_recovery_rate": float(np.mean([float(r.recovered_after_refutation) for r in rec_rs])) if rec_rs else None,
                "refutation_recovery_ci_gold_pp": rec_ci_gold,
                "n_with_refutation": len(rec_rs),
                "total_refuting_turns": sum(r.n_refuting_turns for r in rs),
                "confirming_only_solve_rate": float(np.mean([float(r.solved) for r in no_ref_rs])) if no_ref_rs else None,
                "n_without_refutation": len(no_ref_rs),
                "mean_turns": float(np.mean([r.n_turns for r in rs])),
                "mean_think_tokens": float(np.mean([r.total_think_tokens for r in rs])),
                "mean_note_tokens": float(np.mean([r.total_note_tokens for r in rs])),
                "mean_extra_llm_calls": float(np.mean([r.extra_llm_calls for r in rs])),
                "n_empty_notes": total_empty_notes,
                "empty_note_rate": round(total_empty_notes / total_note_calls, 4) if total_note_calls > 0 else 0.0,
                "n_context_overflow": sum(1 for r in rs if r.context_overflow),
                "context_overflow_rate": round(float(np.mean([r.context_overflow for r in rs])), 4),
            }
        )

    contrasts: dict[str, dict[str, Any]] = {}
    for bench in sorted({r.benchmark for r in results}):
        keep_rs = grouped.get((bench, "keep_all"), [])
        if not keep_rs:
            continue
        bench_c: dict[str, Any] = {}
        for pol in ("strip_all", "keep_remind", "isolated_notes_strip", "error_gated_evict", "keep_last"):
            pol_rs = grouped.get((bench, pol), [])
            if pol_rs:
                bench_c[f"{pol}_minus_keep_all_gold_cluster"] = _e5_pair_ci(pol_rs, keep_rs, "gold_cluster_id")
                bench_c[f"{pol}_minus_keep_all_db_cluster"] = _e5_pair_ci(pol_rs, keep_rs, "db_name")
        if bench_c:
            contrasts[bench] = bench_c

    h = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return {"cells": rows, "contrasts": contrasts, "summary_sha256": h}
