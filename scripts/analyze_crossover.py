#!/usr/bin/env python3
"""Turn raw crossover episodes into the numbers used in the paper.

    analyze_crossover.py <raw-dir> [<raw-dir> ...] --out results/crossover/summary.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from itlock.crossover.analysis import cell, cluster_ci, diff_ci, load, show, table
from itlock.crossover.env import RESULTS
from itlock.crossover.items import build_items

def auroc(neg: list[float], pos: list[float]) -> float:
    n, p = np.asarray(neg), np.asarray(pos)
    d = p[:, None] - n[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def surprise(path: Path) -> dict:
    rows = load(path)
    out = {}
    for ctx in ("keep", "strip"):
        for fate in RESULTS:
            rs = cell(rows, context=ctx, results=fate)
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
            out[f"{ctx}|{fate}"] = {"auroc": auroc(neg, pos), "same_text_wins": cluster_ci(np.asarray(wins), clusters), "n": len(rs)}
    return out


def note_completeness(recs: list[dict], split: str) -> dict:
    """Share of distinct notes that hold every value the task needs from that result, copied exactly."""
    items = {i.item_id: i for i in build_items(split)}
    need = {"open_incident": ("base_weight",), "query_telemetry": ("delta_offset",), "get_change_policy": ("tier_mult", "tier_pad")}
    seen: dict[tuple, bool] = {}
    for r in recs:
        it = items[r["item_id"]]
        for s in r["steps"]:
            if r["results"] == "notes" and s["kind"] in need:
                note = s["note"].replace(" ", "").replace("`", "").replace('"', "")
                has = lambda name, v: re.search(rf"(?:^|\W){name}\W*[=:]\W*{re.escape(str(v))}(?:\W|$)", note, re.M) is not None
                ok = all(has(f, it.param_inputs[f]) for f in need[s["kind"]])
                if s["kind"] == "query_telemetry":
                    ok = ok and it.approval_code in note
                seen[(r["item_id"], s["kind"], s["result"])] = ok
    return {"n": len(seen), "complete": float(np.mean(list(seen.values()))) if seen else None}


def analyse(raw: Path) -> dict:
    recs = load(raw / "episodes.jsonl.gz")
    if (raw / "transplant.jsonl.gz").exists():
        recs += load(raw / "transplant.jsonl.gz")
    pols = list(dict.fromkeys(r["policy"] for r in recs))
    est: dict[str, dict] = {}

    def add(name: str, metric: str, a: dict, b: dict) -> None:
        if cell(recs, **a) and cell(recs, **b):
            est[name] = diff_ci(recs, metric, a, b)

    for fate in RESULTS:
        for ev in ("agree", "conflict"):
            here = dict(results=fate, evidence=ev)
            for metric in ("success", "locked_in", "memory_ok", "target_correct"):
                add(f"{metric}: keep-strip | {fate} {ev}", metric, dict(policy="keep", **here), dict(policy="strip", **here))
            for pol in pols:
                if pol not in ("keep", "strip", "transplant"):
                    for base in ("keep", "strip"):
                        for metric in ("success", "locked_in"):
                            add(f"{metric}: {pol}-{base} | {fate} {ev}", metric, dict(policy=pol, **here), dict(policy=base, **here))
            add(f"target_correct: transplant-keep | {fate} {ev}", "target_correct", dict(policy="transplant", **here), dict(policy="keep", **here))
        for metric in ("success", "memory_ok"):
            add(f"{metric}: keep-strip | {fate} all", metric, dict(policy="keep", results=fate), dict(policy="strip", results=fate))
        for pol in pols:
            if pol not in ("keep", "strip", "transplant"):
                for base in ("keep", "strip"):
                    add(f"success: {pol}-{base} | {fate} all", "success", dict(policy=pol, results=fate), dict(policy=base, results=fate))
    for ev in ("agree", "conflict"):
        add(f"target_correct: transplant-keep | all {ev}", "target_correct", dict(policy="transplant", evidence=ev), dict(policy="keep", evidence=ev))
    # Ways to run an agent whose old results are dropped to save space.
    for pol in ("keep", "strip"):
        add(f"success: strip with notes-{pol} without | all", "success", dict(policy="strip", results="notes"), dict(policy=pol, results="removed"))
    add("success: strip with notes-strip with visible | all", "success", dict(policy="strip", results="notes"), dict(policy="strip", results="visible"))

    rows = table(recs)
    out = {"meta": json.loads((raw / "meta.json").read_text()), "cells": rows, "estimates": est}
    out["notes"] = note_completeness(recs, out["meta"]["split"])
    ntoks = [r.get("note_tokens", 0) for r in recs if r["results"] == "notes" and r["policy"] == "strip"]
    out["notes"]["mean_note_tokens"] = float(np.mean(ntoks)) if ntoks else 0.0
    out["locked_in_if_submitted"] = {
        f"{r['policy']} | {r['results']}": r["locked"] / r["submitted"] if r["submitted"] else None for r in rows if r["evidence"] == "conflict"
    }
    eligible = [r for r in recs if r["policy"] == "transplant"]
    out["transplant_share"] = len(eligible) / max(1, len(cell(recs, policy="keep")))
    out["by_domain"] = {
        d: diff_ci([r for r in recs if r["domain"] == d], "locked_in", dict(policy="keep", results="visible", evidence="conflict"), dict(policy="strip", results="visible", evidence="conflict"))
        for d in sorted({r["domain"] for r in recs})
        if cell(recs, policy="keep", results="visible", evidence="conflict", domain=d) and cell(recs, policy="strip", results="visible", evidence="conflict", domain=d)
    }
    out["mean_success"] = {
        p: {f: float(np.mean([r["success"] for r in rows if (r["policy"], r["results"]) == (p, f)])) for f in RESULTS if cell(rows, policy=p, results=f)}
        for p in pols if p != "transplant"
    }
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
        print("mean success:", {k: {f: round(x, 3) for f, x in v.items()} for k, v in r["mean_success"].items()})
        print("notes:", r["notes"], "transplant share:", round(r["transplant_share"], 3))
        print("locked in if submitted:", {k: round(v, 3) for k, v in r["locked_in_if_submitted"].items() if v is not None})
        print("lock-in keep-strip by domain, visible:", {k: [round(100 * v[x], 1) for x in ("mean", "lo", "hi")] for k, v in r["by_domain"].items()})
        if "surprise" in r:
            print("surprise:", json.dumps(r["surprise"]))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
