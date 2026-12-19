#!/usr/bin/env python3
"""Aggregate Stage-1 vLLM + White-Box JSON reports into a publication-grade 1-page GO / NO-GO verdict."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


def _fmt_pct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{100.0 * x:+.1f}pp"


def _fmt_rate(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{100.0 * x:.1f}%"


def _fmt_ci(ci: dict[str, Any] | None) -> str:
    if not ci:
        return "—"
    return f"{100.0 * ci['mean']:+.1f} [{100.0 * ci['ci_low']:+.1f}, {100.0 * ci['ci_high']:+.1f}]"


def evaluate_reports(stage1_dir: Path, whitebox_dir: Path) -> dict[str, Any]:
    """Load all completed Stage-1 and White-Box JSON reports and evaluate GO/NO-GO criteria."""
    s1_reports: dict[str, dict[str, Any]] = {}
    for p in sorted(stage1_dir.glob("*/*_stage1_report.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        s1_reports[data["model_key"]] = data

    wb_reports: dict[str, dict[str, Any]] = {}
    for p in sorted(whitebox_dir.glob("*/*_whitebox_summary.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        wb_reports[data["model_key"]] = data

    dd_pass_fams: set[str] = set()
    self_or_causal_fams: set[str] = set()
    sgte_pass_fams: set[str] = set()
    min_ne = 1.0
    rows: list[dict[str, Any]] = []

    for mkey, rep in sorted(s1_reports.items()):
        fam = rep["family"]
        med = rep["controlled_medium"]
        s = med["summary_all_256"]
        oos = med["oos_sgte_224"]

        dc = s["delta_confirm_keep_minus_strip"]
        dr = s["delta_refute_strip_minus_keep"]
        dd = s["delta_double_dissociation"]
        ds = s["delta_self_authorship"]
        dk = oos["delta_sgte_vs_keep"]
        dst = oos["delta_sgte_vs_strip"]

        cell_ne = list(s["natural_ending_rates"].values())
        model_min_ne = min(cell_ne) if cell_ne else 0.0
        min_ne = min(min_ne, model_min_ne)

        dd_ok = (dc["mean"] > 0.0) and (dr["mean"] > 0.0) and (dd["ci_low"] > 0.0)
        if dd_ok:
            dd_pass_fams.add(fam)

        wb = wb_reports.get(mkey)
        wb_damp_ok = False
        if wb is not None:
            g_mask = wb["causal_gains_vs_keep"]["kv_mask_body_minus_keep"]
            g_d4 = wb["causal_gains_vs_keep"]["damp_delta4_minus_keep"]
            wb_damp_ok = (g_mask["ci_low"] > 0.0) or (g_d4["ci_low"] > 0.0)

        self_ok = (ds["ci_low"] > 0.0) or wb_damp_ok
        if self_ok:
            self_or_causal_fams.add(fam)

        sgte_ok = (
            dk["mean"] > 0.0
            and dst["mean"] > 0.0
            and oos["eval_kv_reduction_ratio"] > 0.0
        )
        if sgte_ok:
            sgte_pass_fams.add(fam)

        rows.append(
            {
                "model_key": mkey,
                "family": fam,
                "arch": rep["arch"],
                "acc_keep_confirm": s["acc_keep_confirm"],
                "acc_strip_confirm": s["acc_strip_confirm"],
                "acc_keep_refute": s["acc_keep_refute"],
                "acc_strip_refute": s["acc_strip_refute"],
                "acc_3p_refute": s["acc_third_party_refute"],
                "lockin_keep": s["lockin_keep_refute"],
                "lockin_strip": s["lockin_strip_refute"],
                "delta_confirm": dc,
                "delta_refute": dr,
                "delta_dd": dd,
                "delta_self": ds,
                "oos_auroc": oos["eval_auroc_composite"],
                "oos_sgte_vs_keep": dk,
                "oos_sgte_vs_strip": dst,
                "oos_kv_red": oos["eval_kv_reduction_ratio"],
                "min_ne": model_min_ne,
                "dd_ok": dd_ok,
                "self_or_causal_ok": self_ok,
                "sgte_ok": sgte_ok,
                "bfcl": rep.get("bfcl_v3_100"),
                "sunk_short": rep.get("sunk_sweep_short"),
                "sunk_ext": rep.get("sunk_sweep_extended"),
                "whitebox": wb,
            }
        )

    c1 = len(dd_pass_fams) >= 3
    c2 = len(self_or_causal_fams) >= 1
    c3 = len(sgte_pass_fams) >= 3
    verdict = "GO" if (c1 and c2 and c3) else "NO-GO"

    return {
        "verdict": verdict,
        "n_models": len(rows),
        "n_whitebox": len(wb_reports),
        "families_passing_dd": sorted(dd_pass_fams),
        "families_passing_self_or_causal": sorted(self_or_causal_fams),
        "families_passing_sgte": sorted(sgte_pass_fams),
        "criterion_1_dd_ge_3": c1,
        "criterion_2_self_or_causal": c2,
        "criterion_3_sgte_pareto": c3,
        "global_min_natural_ending": min_ne if rows else 0.0,
        "rows": rows,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# Stage-1 Kill-Gate Verdict: **{summary['verdict']}**",
        "",
        f"- **Models completed**: {summary['n_models']} controlled/BFCL, {summary['n_whitebox']} white-box",
        f"- **Criterion 1 (Double Dissociation >= 3 families, 95% CI > 0)**: {'PASS' if summary['criterion_1_dd_ge_3'] else 'FAIL'} ({summary['families_passing_dd']})",
        f"- **Criterion 2 (Self-Authorship or Causal KV Dampening)**: {'PASS' if summary['criterion_2_self_or_causal'] else 'FAIL'} ({summary['families_passing_self_or_causal']})",
        f"- **Criterion 3 (Out-of-Sample SGTE beats keep & strip + KV cut)**: {'PASS' if summary['criterion_3_sgte_pareto'] else 'FAIL'} ({summary['families_passing_sgte']})",
        f"- **Global min natural-ending rate**: {_fmt_rate(summary['global_min_natural_ending'])}",
        "",
        "## 1. Controlled 256-Pair Double-Dissociation & Out-of-Sample SGTE (224 eval pairs)",
        "",
        "| Model | Family | Δ Confirm (K−S) | Δ Refute (S−K) | Δ DD [95% CI] | Δ Self (3P−K) [95% CI] | OOS AUROC | SGTE vs Keep | SGTE vs Strip | KV Cut | Min NE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["rows"]:
        lines.append(
            f"| `{r['model_key']}` | {r['family']} | {_fmt_pct(r['delta_confirm']['mean'])} | "
            f"{_fmt_pct(r['delta_refute']['mean'])} | {_fmt_ci(r['delta_dd'])} | "
            f"{_fmt_ci(r['delta_self'])} | {r['oos_auroc']:.3f} | "
            f"{_fmt_ci(r['oos_sgte_vs_keep'])} | {_fmt_ci(r['oos_sgte_vs_strip'])} | "
            f"{_fmt_rate(r['oos_kv_red'])} | {_fmt_rate(r['min_ne'])} |"
        )

    lines.extend(["", "## 2. White-Box Mechanistic & Hybrid SSM Ablation", ""])
    wb_rows = [r for r in summary["rows"] if r["whitebox"] is not None]
    if wb_rows:
        lines.append("| Model | Arch | CAR Keep | CAR 3P | Keep Ref | Damp δ=4 | KV Mask | KV Mask+3 | Strip Text | Min NE |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in wb_rows:
            wb = r["whitebox"]
            car = wb["attention_car"]
            acc = wb["refuting_accuracy"]
            wne = min(wb["natural_ending_rates"].values())
            lines.append(
                f"| `{r['model_key']}` | {r['arch']} | "
                f"{car['mean_car_keep_think']:.3f} | "
                f"{(f'{car[\"mean_car_third_party\"]:.3f}' if car['mean_car_third_party'] is not None else '—')} | "
                f"{_fmt_rate(acc['keep_delta0'])} | {_fmt_rate(acc['damp_delta4'])} | "
                f"{_fmt_rate(acc['kv_mask_body'])} | {_fmt_rate(acc['kv_mask_plus_buf3'])} | "
                f"{_fmt_rate(acc['strip_text'])} | {_fmt_rate(wne)} |"
            )
    else:
        lines.append("_No white-box summaries completed yet._")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile Stage-1 GO/NO-GO verdict markdown.")
    parser.add_argument("--stage1-dir", type=Path, required=True)
    parser.add_argument("--whitebox-dir", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = evaluate_reports(args.stage1_dir, args.whitebox_dir)
    md = render_markdown(summary)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
