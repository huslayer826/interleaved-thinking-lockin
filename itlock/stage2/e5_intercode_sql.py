"""Real public InterCode-SQL (Spider 1.0 dev) loader for Stage-2 Block E5 external validity.

Loads unmodified tasks and databases directly from `data/intercode_sql/ic_spider_dev.json`
and `data/intercode_sql/ic_spider_dbs.sql` (Princeton NLP `princeton-nlp/intercode`, MIT License;
underlying Spider 1.0 dataset, CC BY-SA 4.0).

Zero synthetic tasks, zero stale-note prompt hacks, and zero hidden `"match"` oracle leakage.
"""

from __future__ import annotations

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
_RAW_TASKS_CACHE: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class InterCodeSQLTask:
    task_id: str
    index: int
    db: str
    hardness: str
    query: str
    gold_sql: str
    ordered: bool


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
            # Strip MySQL prefix lengths such as `Year_awarded`(255) -> `Year_awarded`.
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


def load_intercode_sql_tasks(data_dir: Path = _DATA_DIR) -> list[InterCodeSQLTask]:
    """Load all 1,034 real public InterCode-SQL Spider dev tasks."""
    global _RAW_TASKS_CACHE
    if data_dir == _DATA_DIR and _RAW_TASKS_CACHE is not None:
        raw_tasks = _RAW_TASKS_CACHE
    else:
        dev_path = data_dir / "ic_spider_dev.json"
        if not dev_path.exists():
            raise FileNotFoundError(f"Missing real InterCode-SQL task file: {dev_path}")
        raw_tasks = json.loads(dev_path.read_text(encoding="utf-8"))
        if data_dir == _DATA_DIR:
            _RAW_TASKS_CACHE = raw_tasks

    tasks: list[InterCodeSQLTask] = []
    for idx, row in enumerate(raw_tasks):
        gold = str(row["gold"]).strip()
        ordered = bool(re.search(r"\bORDER\s+BY\b", gold, re.IGNORECASE))
        tasks.append(
            InterCodeSQLTask(
                task_id=f"ic_spider_dev_{idx:04d}_{row['db']}",
                index=idx,
                db=str(row["db"]),
                hardness=str(row.get("hardness", "unknown")),
                query=str(row["query"]).strip(),
                gold_sql=gold,
                ordered=ordered,
            )
        )
    return tasks


def intercode_sql_provenance(data_dir: Path = _DATA_DIR) -> dict[str, Any]:
    """Return immutable provenance, license, and file checksum metadata for paper disclosure."""
    dev_path = data_dir / "ic_spider_dev.json"
    dbs_path = data_dir / "ic_spider_dbs.sql"
    return {
        "source_url": INTERCODE_SOURCE_URL,
        "license": INTERCODE_LICENSE,
        "ic_spider_dev_sha256": _sha256_file(dev_path),
        "ic_spider_dbs_sha256": _sha256_file(dbs_path),
        "n_total_tasks": len(load_intercode_sql_tasks(data_dir)),
        "n_databases": len(load_spider_sqlite_scripts(data_dir)),
    }


def select_intercode_sql_tasks(
    limit: int = 0,
    per_db: int = 0,
    hardness: list[str] | None = None,
    data_dir: Path = _DATA_DIR,
) -> list[InterCodeSQLTask]:
    """Deterministically select full or stratified real InterCode-SQL tasks.

    When `per_db > 0`, selects up to `per_db` tasks per Spider database in round-robin order
    across hardness strata (`easy`, `medium`, `hard`, `extra`) so all 20 databases and all
    difficulty levels are represented without any outcome-based filtering.
    """
    tasks = load_intercode_sql_tasks(data_dir)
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
    data_dir: Path = _DATA_DIR,
) -> list[SQLiteInterCodeEnv]:
    """Build real executable SQLite environments for public InterCode-SQL (Spider 1.0 dev) tasks.

    Pre-computes each task's hidden gold execution result on the real Spider database once;
    during episodes, the live environment NEVER leaks `"match"` or gold answers to the agent.
    """
    scripts = load_spider_sqlite_scripts(data_dir)
    tasks = select_intercode_sql_tasks(limit=limit, per_db=per_db, hardness=hardness, data_dir=data_dir)

    # Precompute gold query outputs once per DB to avoid re-initializing the same DB 50+ times.
    conns: dict[str, sqlite3.Connection] = {}
    envs: list[SQLiteInterCodeEnv] = []
    try:
        for t in tasks:
            if t.db not in conns:
                c = sqlite3.connect(":memory:")
                c.execute("PRAGMA foreign_keys = OFF;")
                c.executescript(scripts[t.db])
                conns[t.db] = c
            gold_rows = conns[t.db].execute(t.gold_sql).fetchall()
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
                    expected_rows=gold_rows,
                    max_turns=max_turns,
                    ordered=t.ordered,
                    require_explicit_submit=True,
                    db_name=t.db,
                    hardness=t.hardness,
                )
            )
    finally:
        for c in conns.values():
            c.close()
    return envs


def intercode_sql_fingerprint(
    limit: int = 0,
    per_db: int = 0,
    hardness: list[str] | None = None,
    data_dir: Path = _DATA_DIR,
) -> str:
    """Immutable SHA-256 fingerprint of the selected real InterCode-SQL task suite."""
    tasks = select_intercode_sql_tasks(limit=limit, per_db=per_db, hardness=hardness, data_dir=data_dir)
    payload = [
        {
            "task_id": t.task_id,
            "db": t.db,
            "hardness": t.hardness,
            "query": t.query,
            "gold_sql": t.gold_sql,
        }
        for t in tasks
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
