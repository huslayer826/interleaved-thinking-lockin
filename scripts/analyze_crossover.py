#!/usr/bin/env python3
"""Turn raw crossover episodes into the numbers used in the paper.

    analyze_crossover.py <raw-dir> [<raw-dir> ...] --out results/crossover/summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from itlock.crossover.analysis import cell, cluster_ci, diff_ci, load, paired_diff, rate, show, table

CONTEXTS = [(c, e) for c in (False, True) for e in ("agree", "conflict")]


def auroc(neg: list[float], pos: list[float]) -> float:
    n, p = np.asarray(neg), np.asarray(pos)
    d = p[:, None] - n[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def surprise(path: Path) -> dict:
    rows = load(path)
    out = {}
    for ctx in ("keep", "strip"):
        for clr in (False, True):
            rs = cell(rows, context=ctx, cleared=clr)
            if not rs:
                continue
            mean = {(r["item_id"], r["prior"], r["truth"]): float(np.mean(r["nll"])) for r in rs}
            neg = [v for (i, p, t), v in mean.items() if p == t]
            pos = [v for (i, p, t), v in mean.items() if p != t]
            # Same live text, opposite prior: the cleanest comparison.
            wins, clusters = [], []
            arch = {r["item_id"]: r["archetype_id"] for r in rs}
            for (i, p, t), v in mean.items():
                if p != t and (i, t, t) in mean:
                    wins.append(float(v > mean[(i, t, t)]))
                    clusters.append(arch[i])
            out[f"{ctx}|{'cleared' if clr else 'retained'}"] = {"auroc": auroc(neg, pos), "same_text_wins": cluster_ci(np.asarray(wins), clusters), "n": len(rs)}
    return out


def analyse(raw: Path) -> dict:
    recs = load(raw / "episodes.jsonl.gz")
    if (raw / "transplant.jsonl.gz").exists():
        recs += load(raw / "transplant.jsonl.gz")
    pols = list(dict.fromkeys(r["policy"] for r in recs))
    est: dict[str, dict] = {}

    def add(name: str, metric: str, a: dict, b: dict) -> None:
        if cell(recs, **a) and cell(recs, **b):
            est[name] = diff_ci(recs, metric, a, b)

    for clr in (False, True):
        tag = "cleared" if clr else "retained"
        for ev in ("agree", "conflict"):
            for metric in ("success", "locked_in", "memory_ok", "target_correct"):
                add(f"{metric}: keep-strip | {tag} {ev}", metric, dict(policy="keep", cleared=clr, evidence=ev), dict(policy="strip", cleared=clr, evidence=ev))
            for pol in pols:
                if pol not in ("keep", "strip", "transplant"):
                    for base in ("keep", "strip"):
                        for metric in ("success", "locked_in", "memory_ok"):
                            add(f"{metric}: {pol}-{base} | {tag} {ev}", metric, dict(policy=pol, cleared=clr, evidence=ev), dict(policy=base, cleared=clr, evidence=ev))
            add(f"target_correct: transplant-keep | {tag} {ev}", "target_correct", dict(policy="transplant", cleared=clr, evidence=ev), dict(policy="keep", cleared=clr, evidence=ev))
        for metric in ("success", "memory_ok"):
            add(f"{metric}: keep-strip | {tag} all", metric, dict(policy="keep", cleared=clr), dict(policy="strip", cleared=clr))
    # Average over the four contexts, each weighted equally.
    for pol in pols:
        for base in ("keep", "strip"):
            if pol in (base, "transplant"):
                continue
            add(f"success: {pol}-{base} | all contexts", "success", dict(policy=pol), dict(policy=base))

    rows = table(recs)
    out = {"meta": json.loads((raw / "meta.json").read_text()), "cells": rows, "estimates": est}
    out["mean_success"] = {p: float(np.mean([r["success"] for r in rows if r["policy"] == p])) for p in pols if p != "transplant"}
    if (raw / "surprise.jsonl.gz").exists():
        out["surprise"] = surprise(raw / "surprise.jsonl.gz")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = {}
    for raw in a.raw:
        r = res[raw.name] = analyse(raw)
        print(f"\n=== {raw.name}\n{show(r['cells'])}")
        for k, v in r["estimates"].items():
            if v["mean"] or v["lo"] or v["hi"]:
                star = "*" if v["lo"] > 0 or v["hi"] < 0 else " "
                print(f"{star} {k:62s} {100 * v['mean']:+6.1f} [{100 * v['lo']:+6.1f}, {100 * v['hi']:+6.1f}] n={v['n']}")
        print("mean success over contexts:", {k: round(v, 3) for k, v in r["mean_success"].items()})
        if "surprise" in r:
            print("surprise:", json.dumps(r["surprise"]))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
