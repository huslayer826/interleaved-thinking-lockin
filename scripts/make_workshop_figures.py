#!/usr/bin/env python3
"""Generate publication-grade vector PDF figures for Paper 3 (AIF @ ICLR 2027) from committed JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_pillar1_cross_family(p1_dir: Path, out_pdf: Path) -> None:
    """Figure 1: 4-family Pillar-1 Confirm vs. Refute accuracy + Delta_refute (95% CI) + SGTE-Raw vs CS-GTE AUROC."""
    model_order = [
        ("gpt-oss-20b", "gpt-oss-20b\n(Native)"),
        ("olmo-3-7b-think", "OLMo-3-7B\n(Native)"),
        ("nemotron-nano-9b-v2", "Nemotron-9B\n(Hybrid SSM*)"),
        ("phi-4-reasoning", "Phi-4-14B\n(Off-Tmpl*)"),
    ]
    rows = []
    for key, label in model_order:
        sp = p1_dir / key / f"{key}_turn2_summary.json"
        if sp.exists():
            rows.append((key, label, _load(sp)))
    if not rows:
        print("No Pillar-1 summaries found; skipping Figure 1.", file=sys.stderr)
        return

    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.25), constrained_layout=True)

    # Panel A: Delta_refute vs Delta_confirm with 95% CIs
    ax = axes[0]
    x = np.arange(len(rows))
    w = 0.36
    d_ref = [r[2]["estimands"]["delta_refute_strip_minus_keep"]["mean"] * 100.0 for r in rows]
    d_ref_lo = [d - r[2]["estimands"]["delta_refute_strip_minus_keep"]["ci_low"] * 100.0 for d, r in zip(d_ref, rows)]
    d_ref_hi = [r[2]["estimands"]["delta_refute_strip_minus_keep"]["ci_high"] * 100.0 - d for d, r in zip(d_ref, rows)]

    d_conf = [r[2]["estimands"]["delta_confirm_keep_minus_strip"]["mean"] * 100.0 for r in rows]
    d_conf_lo = [d - r[2]["estimands"]["delta_confirm_keep_minus_strip"]["ci_low"] * 100.0 for d, r in zip(d_conf, rows)]
    d_conf_hi = [r[2]["estimands"]["delta_confirm_keep_minus_strip"]["ci_high"] * 100.0 - d for d, r in zip(d_conf, rows)]

    ax.axhline(0.0, color="#555555", lw=0.8, ls="--")
    ax.bar(x - w / 2, d_ref, w, yerr=[d_ref_lo, d_ref_hi], capsize=2.5, color="#C44E52", label=r"$\Delta_{\mathrm{refute}}$ (strip$-$keep)")
    ax.bar(x + w / 2, d_conf, w, yerr=[d_conf_lo, d_conf_hi], capsize=2.5, color="#4C72B0", label=r"$\Delta_{\mathrm{confirm}}$ (keep$-$strip)")
    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in rows], fontsize=6.8)
    ax.set_ylabel("Accuracy Delta (pp)")
    ax.set_title("(a) 2-Turn Forgetting Effects")
    ax.legend(frameon=False, loc="best", fontsize=6.5)

    # Panel B: 5-Arm Attribution on Plan-Refuting Turns (primary models with arm_a)
    ax = axes[1]
    arm_keys = [
        ("keep_think:plan_refuting", "Keep"),
        ("arm_a_cross_model_think:plan_refuting", "Arm(a)\nX-Model"),
        ("arm_b_self_in_user_neutral:plan_refuting", "Arm(b)\nUser"),
        ("arm_c_external_unverified:plan_refuting", "Arm(c)\nUnverif"),
        ("strip_think:plan_refuting", "Strip"),
    ]
    colors = ["#4C72B0", "#55A868", "#DD8452", "#8172B3"]
    ax_x = np.arange(len(arm_keys))
    for i, (key, label, data) in enumerate(rows):
        vals = [data["cell_accuracy"].get(ak, np.nan) * 100.0 for ak, _ in arm_keys]
        ax.plot(ax_x, vals, marker="o", lw=1.4, ms=4, color=colors[i % len(colors)], label=label.split("\n")[0])
    ax.set_xticks(ax_x)
    ax.set_xticklabels([al for _, al in arm_keys], fontsize=6.6)
    ax.set_ylabel("Refute Accuracy (%)")
    ax.set_title("(b) Causal Attribution Arms")
    ax.legend(frameon=False, loc="best", fontsize=6.3)

    # Panel C: Raw Prefill NLL (SGTE-Raw) vs Contrastive Surprise (CS-GTE) AUROC
    ax = axes[2]
    raw_auroc = [r[2]["oos_sgte"]["eval_auroc_composite"] for r in rows]
    cs_auroc = [
        r[2]["oos_cs_gte"]["eval_auroc_composite"] if "oos_cs_gte" in r[2] else np.nan
        for r in rows
    ]
    ax.axhline(0.5, color="#555555", lw=0.8, ls="--")
    ax.bar(x - w / 2, raw_auroc, w, color="#8C8C8C", label="SGTE-Raw (NLL)")
    ax.bar(x + w / 2, cs_auroc, w, color="#2A9D8F", label="CS-GTE (Contrastive)")
    ax.set_ylim(0.4, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in rows], fontsize=6.8)
    ax.set_ylabel("Contradiction AUROC")
    ax.set_title("(c) Raw vs. Contrastive Gate")
    ax.legend(frameon=False, loc="best", fontsize=6.5)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def plot_pillar2_multiturn(p2_dir: Path, out_pdf: Path) -> None:
    """Figure 2: 5-Turn Stateful Horizon — Confirm/Refute Policies + Amnesia vs Lock-In + CS-GTE."""
    files = sorted(p2_dir.glob("*/*_multiturn_summary.json"))
    if not files:
        print("No Pillar-2 multi-turn summaries found; skipping Figure 2.", file=sys.stderr)
        return
    models = [_load(f) for f in files]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.2), constrained_layout=True)

    ax = axes[0]
    x = np.arange(len(models))
    w = 0.24
    kc = [m["cell_accuracy"]["keep_all:plan_confirming"] * 100.0 for m in models]
    sc = [m["cell_accuracy"]["strip_all:plan_confirming"] * 100.0 for m in models]
    kr = [m["cell_accuracy"]["keep_all:plan_refuting"] * 100.0 for m in models]
    sr = [m["cell_accuracy"]["strip_all:plan_refuting"] * 100.0 for m in models]
    ax.bar(x - 1.5 * w, kc, w, color="#4C72B0", label="Keep (Confirm)")
    ax.bar(x - 0.5 * w, sc, w, color="#A1C9F4", label="Strip (Confirm)")
    ax.bar(x + 0.5 * w, kr, w, color="#C44E52", label="Keep (Refute)")
    ax.bar(x + 1.5 * w, sr, w, color="#FF9F9B", label="Strip (Refute)")
    ax.set_xticks(x)
    ax.set_xticklabels([m["model_key"] for m in models], fontsize=7.2)
    ax.set_ylabel("Turn-5 Accuracy (%)")
    ax.set_title("(a) 5-Turn Stateful Horizon: Keep vs. Strip")
    ax.legend(frameon=False, ncol=2, fontsize=6.4, loc="lower right")

    ax = axes[1]
    keep_m = [m["oos_cs_gte"]["eval_acc_keep_all_mixed"] * 100.0 for m in models]
    strip_m = [m["oos_cs_gte"]["eval_acc_strip_all_mixed"] * 100.0 for m in models]
    cs_m = [m["oos_cs_gte"]["eval_acc_gate_mixed"] * 100.0 for m in models]
    orc_m = [m["oos_cs_gte"]["eval_acc_oracle_mixed"] * 100.0 for m in models]
    ax.bar(x - 1.5 * w, keep_m, w, color="#8C8C8C", label="Keep-All")
    ax.bar(x - 0.5 * w, strip_m, w, color="#DD8452", label="Strip-All")
    ax.bar(x + 0.5 * w, cs_m, w, color="#2A9D8F", label="CS-GTE (Ours)")
    ax.bar(x + 1.5 * w, orc_m, w, color="#264653", label="Oracle")
    ax.set_xticks(x)
    ax.set_xticklabels([m["model_key"] for m in models], fontsize=7.2)
    ax.set_ylabel("Mixed Solve Rate (%)")
    ax.set_title("(b) OOS Selective Forgetting Policies")
    ax.legend(frameon=False, ncol=2, fontsize=6.4, loc="lower right")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def plot_pillar3_whitebox(p3_dir: Path, out_pdf: Path) -> None:
    """Figure 3: White-box layer-wise attention mass / CAR + causal KV dampening & masking."""
    files = sorted(p3_dir.glob("*/*_whitebox_summary.json"))
    if not files:
        print("No Pillar-3 white-box summaries found; skipping Figure 3.", file=sys.stderr)
        return
    data = _load(files[0])
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.15), constrained_layout=True)

    ax = axes[0]
    t_mass = data["attention_car"].get("layer_mean_think_mass_keep", [])
    r_mass = data["attention_car"].get("layer_mean_tool_resp_mass_keep", [])
    if t_mass and r_mass:
        layers = np.arange(len(t_mass))
        ax.plot(layers, t_mass, color="#C44E52", lw=1.6, label=r"Prior $\langle\mathrm{think}\rangle$")
        ax.plot(layers, r_mass, color="#2A9D8F", lw=1.6, label=r"Refuting $\langle\mathrm{tool\_resp}\rangle$")
        ax.set_xlabel("Transformer Layer")
        ax.set_ylabel("Mean Attention Mass")
        ax.set_title(f"(a) Layer-Wise Attention ({data['model_key']})")
        ax.legend(frameon=False, fontsize=7.0)

    ax = axes[1]
    modes = [
        ("keep_delta0", "Keep\n($\\delta=0$)"),
        ("damp_delta2", "Damp\n($\\delta=2$)"),
        ("damp_delta4", "Damp\n($\\delta=4$)"),
        ("kv_mask_body", "KV Mask\n(Body)"),
        ("kv_mask_plus_buf3", "KV Mask\n(+Buf3)"),
        ("strip_text", "Strip\n(Text)"),
    ]
    vals = [data["refuting_accuracy"].get(m, 0.0) * 100.0 for m, _ in modes]
    cols = ["#8C8C8C", "#E9C46A", "#F4A261", "#2A9D8F", "#264653", "#4C72B0"]
    ax.bar(np.arange(len(modes)), vals, color=cols, width=0.62)
    ax.set_xticks(np.arange(len(modes)))
    ax.set_xticklabels([lb for _, lb in modes], fontsize=6.6)
    ax.set_ylabel("Refute Recovery (%)")
    ax.set_title("(b) Causal KV Intervention")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate AIF @ ICLR 2027 vector PDF figures.")
    parser.add_argument("--results-root", type=Path, default=Path("results/iclr27"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/figures"))
    args = parser.parse_args(argv)
    _setup_style()
    plot_pillar1_cross_family(args.results_root / "pillar1", args.out_dir / "fig1_pillar1_cross_family.pdf")
    plot_pillar2_multiturn(args.results_root / "pillar2_multiturn", args.out_dir / "fig2_pillar2_multiturn.pdf")
    plot_pillar3_whitebox(args.results_root / "pillar3_whitebox", args.out_dir / "fig3_pillar3_whitebox.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
