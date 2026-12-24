"""Cell means and archetype-clustered bootstrap intervals."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

Record = dict[str, Any]


def load(path: Path) -> list[Record]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def cell(records: Iterable[Record], **where: Any) -> list[Record]:
    return [r for r in records if all(r[k] == v for k, v in where.items())]


def paired_diff(a: list[Record], b: list[Record], metric: str) -> tuple[np.ndarray, list[str]]:
    """Per-(item, prior, truth) difference a - b, with the archetype of each pair."""
    key = lambda r: (r["item_id"], r["prior"], r["truth"])
    bm = {key(r): r for r in b}
    d, c = [], []
    for r in a:
        o = bm.get(key(r))
        if o is not None:
            d.append(float(r[metric]) - float(o[metric]))
            c.append(r["archetype_id"])
    return np.asarray(d), c


def cluster_ci(values: np.ndarray, clusters: list[str], n_boot: int = 10000, seed: int = 0) -> dict[str, float]:
    """Mean and 95% percentile interval, resampling whole archetypes."""
    ids = sorted(set(clusters))
    pos = {c: i for i, c in enumerate(ids)}
    idx = np.array([pos[c] for c in clusters])
    s = np.bincount(idx, weights=values, minlength=len(ids))
    n = np.bincount(idx, minlength=len(ids)).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    boot = s[pick].sum(1) / n[pick].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(values)), "clusters": len(ids)}


def diff_ci(records: list[Record], metric: str, a: Record, b: Record, **kw: Any) -> dict[str, float]:
    d, c = paired_diff(cell(records, **a), cell(records, **b), metric)
    return cluster_ci(d, c, **kw)


def rate(records: list[Record], metric: str | Callable[[Record], bool]) -> float:
    f = metric if callable(metric) else (lambda r: r[metric])
    return float(np.mean([bool(f(r)) for r in records])) if records else float("nan")


def table(records: list[Record]) -> list[dict[str, Any]]:
    """One row per policy, clearing level and evidence type."""
    rows = []
    for pol in dict.fromkeys(r["policy"] for r in records):
        for clr in (False, True):
            for ev in ("agree", "conflict"):
                rs = cell(records, policy=pol, cleared=clr, evidence=ev)
                if not rs:
                    continue
                rows.append({
                    "policy": pol, "cleared": clr, "evidence": ev, "n": len(rs),
                    "success": rate(rs, "success"), "target": rate(rs, "target_correct"), "locked": rate(rs, "locked_in"),
                    "memory": rate(rs, "memory_ok"), "submitted": rate(rs, lambda r: r["status"] == "submitted"),
                    "truncated": rate(rs, lambda r: r["status"] == "truncated"), "no_call": rate(rs, lambda r: r["status"] == "no_call"),
                    "steps_out": rate(rs, lambda r: r["status"] == "out_of_steps"),
                    "turns": float(np.mean([r["n_turns"] for r in rs])), "tokens": float(np.mean([r["tokens_out"] for r in rs])),
                })
    return rows


def show(rows: list[dict[str, Any]]) -> str:
    head = ["policy", "cleared", "evidence", "n", "success", "target", "locked", "memory", "submitted", "truncated", "no_call", "steps_out", "turns", "tokens"]
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = [head] + [[fmt(r[h]) for h in head] for r in rows]
    w = [max(len(l[i]) for l in lines) for i in range(len(head))]
    return "\n".join("  ".join(x.ljust(n) for x, n in zip(l, w)) for l in lines)
