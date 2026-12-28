"""Real public InterCode-SQL (Spider 1.0 dev) loader for Stage-2 Block E5 external validity.

Loads unmodified tasks and databases directly from `data/intercode_sql/ic_spider_dev.json`
and `data/intercode_sql/ic_spider_dbs.sql` (Princeton NLP `princeton-nlp/intercode`, MIT License;
underlying Spider 1.0 dataset, CC BY-SA 4.0).

Pre-registered deterministic exclusion rule:
- Excludes all tasks whose gold SQL query returns 0 rows on the upstream Spider database
  (`exclude_empty_gold=True` by default: 91 of 1,034 excluded, including 44 in `wta_1` whose
  four tables are empty in upstream `ic_spider_dbs.sql`), leaving **943** non-empty tasks
  across all **20** Spider databases (**505** unique `(db, normalized_gold_sql)` clusters).
- Zero synthetic tasks, zero stale-note prompt hacks, and zero hidden `"match"` oracle leakage.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from itlock.stage2.e5_benchmarks import SQLiteInterCodeEnv

INTERCODE_SOURCE_URL = "https://github.com/princeton-nlp/intercode"
INTERCODE_LICENSE = "MIT (InterCode) / CC BY-SA 4.0 (Spider 1.0)"
EXPECTED_DEV_SHA256 = "68c9ecb0692c80770f46c724cc073ea76be4f301a294caa532c050546948128e"
EXPECTED_DBS_SHA256 = "61f6e8000cb5bb696f123fa55e111acdcd8da7eca64f452a36fd1a6e5fb1781a"

_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "intercode_sql"
_DB_SQL_CACHE: dict[str, str] | None = None
_PARSED_TASKS_CACHE: list["InterCodeSQLTask"] | None = None
_GOLD_ROWS_CACHE: dict[str, list[tuple[Any, ...]]] | None = None


@dataclass(frozen=True)
class InterCodeSQLTask:
    task_id: str
    index: int
    db: str
    hardness: str
    query: str
    gold_sql: str
    ordered: bool
    gold_cluster_id: str
    gold_row_count: int


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _gold_cluster_key(db: str, gold_sql: str) -> str:
    norm = re.sub(r"\s+", " ", gold_sql.strip().rstrip(";")).lower()
    h = hashlib.sha256(f"{db}\0{norm}".encode("utf-8")).hexdigest()[:16]
    return f"{db}:{h}"


def mysql_dump_block_to_sqlite(block: str) -> str:
    """Convert one per-database MySQL dump block from `ic_spider_dbs.sql` into standard SQLite DDL+DML."""
    out_lines: list[str] = []
    skip_prefixes = (
        "--",
        "/*!",
        "CREATE USER",
        "GRANT ",
        "FLUSH ",
        "CREATE DATABASE",
        "LOCK TABLES",
        "UNLOCK TABLES",
    )
    for raw_ln in block.splitlines():
        s = raw_ln.strip()
        if not s or s.startswith(skip_prefixes):
            continue
        s = re.sub(r"/\*![0-9]*.*?\*/", "", s)
        if re.match(r"^(?:UNIQUE\s+)?(?:KEY|INDEX|CONSTRAINT)\s+", s, re.IGNORECASE):
            continue
        if re.match(r"^PRIMARY\s+KEY\s*\(", s, re.IGNORECASE):
            s = re.sub(r"(`[^`]+`)\(\d+\)", r"\1", s)
        s = re.sub(r"\)\s*ENGINE=.*?;", ");", s)
        s = re.sub(r"\bAUTO_INCREMENT\b", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\bCHARACTER SET\s+\w+", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\bCOLLATE\s+\w+", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\bunsigned\b", "", s, flags=re.IGNORECASE)
        if s.upper().startswith("INSERT INTO"):
            s = s.replace("\\'", "''").replace('\\"', '"').replace("\\n", "\n").replace("\\r", "\r")
        out_lines.append(s)
    text = "\n".join(out_lines)
    text = re.sub(r",(\s*\n\s*\);)", r"\1", text)
    return text


def load_spider_sqlite_scripts(data_dir: Path = _DATA_DIR) -> dict[str, str]:
    """Parse all 20 real Spider databases from `ic_spider_dbs.sql` into SQLite setup scripts."""
    global _DB_SQL_CACHE
    if data_dir == _DATA_DIR and _DB_SQL_CACHE is not None:
        return _DB_SQL_CACHE
    sql_path = data_dir / "ic_spider_dbs.sql"
    if not sql_path.exists():
        raise FileNotFoundError(f"Missing real InterCode-SQL database dump: {sql_path}")
    raw = sql_path.read_text(encoding="utf-8", errors="replace")
    parts = re.split(r"(?m)^USE `([^`]+)`;\s*$", raw)
    scripts = {parts[i]: mysql_dump_block_to_sqlite(parts[i + 1]) for i in range(1, len(parts), 2)}
    if data_dir == _DATA_DIR:
        _DB_SQL_CACHE = scripts
    return scripts


def _load_tasks_with_gold_rows(
    data_dir: Path = _DATA_DIR,
) -> tuple[list[InterCodeSQLTask], dict[str, list[tuple[Any, ...]]]]:
    global _PARSED_TASKS_CACHE, _GOLD_ROWS_CACHE
    if data_dir == _DATA_DIR and _PARSED_TASKS_CACHE is not None and _GOLD_ROWS_CACHE is not None:
        return _PARSED_TASKS_CACHE, _GOLD_ROWS_CACHE

    dev_path = data_dir / "ic_spider_dev.json"
    if not dev_path.exists():
        raise FileNotFoundError(f"Missing real InterCode-SQL task file: {dev_path}")
    raw_tasks = json.loads(dev_path.read_text(encoding="utf-8"))
    scripts = load_spider_sqlite_scripts(data_dir)

    conns: dict[str, sqlite3.Connection] = {}
    tasks: list[InterCodeSQLTask] = []
    gold_rows_map: dict[str, list[tuple[Any, ...]]] = {}
    try:
        for idx, row in enumerate(raw_tasks):
            db = str(row["db"])
            gold = str(row["gold"]).strip()
            task_id = f"ic_spider_dev_{idx:04d}_{db}"
            if db not in conns:
                c = sqlite3.connect(":memory:")
                c.execute("PRAGMA foreign_keys = OFF;")
                c.executescript(scripts[db])
                conns[db] = c
            g_rows = conns[db].execute(gold).fetchall()
            gold_rows_map[task_id] = g_rows
            tasks.append(
                InterCodeSQLTask(
                    task_id=task_id,
                    index=idx,
                    db=db,
                    hardness=str(row.get("hardness", "unknown")),
                    query=str(row["query"]).strip(),
                    gold_sql=gold,
                    ordered=bool(re.search(r"\bORDER\s+BY\b", gold, re.IGNORECASE)),
                    gold_cluster_id=_gold_cluster_key(db, gold),
                    gold_row_count=len(g_rows),
                )
            )
    finally:
        for c in conns.values():
            c.close()

    if data_dir == _DATA_DIR:
        _PARSED_TASKS_CACHE = tasks
        _GOLD_ROWS_CACHE = gold_rows_map
    return tasks, gold_rows_map


def load_intercode_sql_tasks(
    exclude_empty_gold: bool = True,
    data_dir: Path = _DATA_DIR,
) -> list[InterCodeSQLTask]:
    """Load real public InterCode-SQL Spider dev tasks (excluding 91 empty-gold tasks by default)."""
    tasks, _ = _load_tasks_with_gold_rows(data_dir)
    if exclude_empty_gold:
        return [t for t in tasks if t.gold_row_count > 0]
    return list(tasks)


def intercode_sql_provenance(data_dir: Path = _DATA_DIR) -> dict[str, Any]:
    """Return immutable provenance, license, checksum, and deterministic exclusion metadata."""
    dev_path = data_dir / "ic_spider_dev.json"
    dbs_path = data_dir / "ic_spider_dbs.sql"
    all_tasks, _ = _load_tasks_with_gold_rows(data_dir)
    kept = [t for t in all_tasks if t.gold_row_count > 0]
    excluded = [t for t in all_tasks if t.gold_row_count == 0]
    return {
        "source_url": INTERCODE_SOURCE_URL,
        "license": INTERCODE_LICENSE,
        "ic_spider_dev_sha256": _sha256_file(dev_path),
        "ic_spider_dbs_sha256": _sha256_file(dbs_path),
        "n_total_upstream_tasks": len(all_tasks),
        "n_excluded_empty_gold": len(excluded),
        "n_kept_tasks": len(kept),
        "n_databases": len({t.db for t in kept}),
        "n_unique_gold_clusters_kept": len({t.gold_cluster_id for t in kept}),
        "max_gold_row_count_kept": max((t.gold_row_count for t in kept), default=0),
        "excluded_empty_gold_by_db": dict(sorted(Counter(t.db for t in excluded).items())),
        "exclusion_rule": "Deterministic pre-run exclusion of tasks whose upstream gold SQL returns 0 rows on ic_spider_dbs.sql.",
    }


def select_intercode_sql_tasks(
    limit: int = 0,
    per_db: int = 0,
    hardness: list[str] | None = None,
    exclude_empty_gold: bool = True,
    data_dir: Path = _DATA_DIR,
) -> list[InterCodeSQLTask]:
    """Deterministically select full or stratified real InterCode-SQL tasks."""
    tasks = load_intercode_sql_tasks(exclude_empty_gold=exclude_empty_gold, data_dir=data_dir)
    if hardness:
        hset = set(hardness)
        tasks = [t for t in tasks if t.hardness in hset]

    if per_db > 0:
        by_db: dict[str, list[InterCodeSQLTask]] = {}
        for t in tasks:
            by_db.setdefault(t.db, []).append(t)
        selected: list[InterCodeSQLTask] = []
        strata_order = ("easy", "medium", "hard", "extra")
        for db in sorted(by_db):
            buckets: dict[str, list[InterCodeSQLTask]] = {h: [] for h in strata_order}
            other: list[InterCodeSQLTask] = []
            for t in by_db[db]:
                if t.hardness in buckets:
                    buckets[t.hardness].append(t)
                else:
                    other.append(t)
            picked: list[InterCodeSQLTask] = []
            while len(picked) < per_db:
                progressed = False
                for h in strata_order:
                    if buckets[h] and len(picked) < per_db:
                        picked.append(buckets[h].pop(0))
                        progressed = True
                if not progressed:
                    if other and len(picked) < per_db:
                        picked.append(other.pop(0))
                    else:
                        break
            selected.extend(picked)
        tasks = selected

    if limit > 0:
        tasks = tasks[:limit]
    return tasks


def build_intercode_sql_suite(
    limit: int = 0,
    per_db: int = 0,
    hardness: list[str] | None = None,
    max_turns: int = 8,
    exclude_empty_gold: bool = True,
    query_timeout_sec: float = 2.0,
    row_cap: int = 5000,
    data_dir: Path = _DATA_DIR,
) -> list[SQLiteInterCodeEnv]:
    """Build real executable read-only SQLite environments for public InterCode-SQL tasks."""
    scripts = load_spider_sqlite_scripts(data_dir)
    _, gold_rows_map = _load_tasks_with_gold_rows(data_dir)
    tasks = select_intercode_sql_tasks(
        limit=limit,
        per_db=per_db,
        hardness=hardness,
        exclude_empty_gold=exclude_empty_gold,
        data_dir=data_dir,
    )

    envs: list[SQLiteInterCodeEnv] = []
    for t in tasks:
        instruction = (
            f"Database: `{t.db}` (SQLite).\n"
            f"Task: {t.query}\n"
            "Explore the live schema first with `execute_sql` (e.g., "
            "`SELECT name FROM sqlite_master WHERE type='table';` and `PRAGMA table_info(table_name);`), "
            "test your query on the live database, and call `submit_sql` with your final SQL query."
        )
        envs.append(
            SQLiteInterCodeEnv(
                task_id=t.task_id,
                instruction=instruction,
                setup_sql=scripts[t.db],
                expected_rows=gold_rows_map[t.task_id],
                max_turns=max_turns,
                ordered=t.ordered,
                require_explicit_submit=True,
                db_name=t.db,
                hardness=t.hardness,
                gold_cluster_id=t.gold_cluster_id,
                query_timeout_sec=query_timeout_sec,
                row_cap=row_cap,
            )
        )
    return envs


def intercode_sql_fingerprint(
    limit: int = 0,
    per_db: int = 0,
    hardness: list[str] | None = None,
    exclude_empty_gold: bool = True,
    data_dir: Path = _DATA_DIR,
) -> str:
    """Immutable SHA-256 fingerprint of the selected real InterCode-SQL task suite."""
    tasks = select_intercode_sql_tasks(
        limit=limit,
        per_db=per_db,
        hardness=hardness,
        exclude_empty_gold=exclude_empty_gold,
        data_dir=data_dir,
    )
    payload = [
        {
            "task_id": t.task_id,
            "db": t.db,
            "hardness": t.hardness,
            "query": t.query,
            "gold_sql": t.gold_sql,
            "gold_cluster_id": t.gold_cluster_id,
        }
        for t in tasks
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
