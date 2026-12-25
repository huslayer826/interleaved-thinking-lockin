"""Deterministic offline unit tests for Stage-2 E3 behavioral confounds & domain audit."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from itlock.crossover.formats import FORMATS, Step
from itlock.crossover.items import build_items
from itlock.models import BannedModelError
from itlock.stage2.e3_confounds import (
    SWAP_ARMS,
    SamplingSpec,
    audit_domain_commitment_from_episodes,
    build_cue_swap_items,
    build_drift_extra_observation,
    build_stress_system_prompt,
    build_swap_prompt,
    build_wait_continuation_prompt,
    compute_dose_response_slope,
    detect_pre_live_commitment,
    validate_cross_model_rewrite,
    validate_e3_models,
)


def test_e3_qwen_ban_enforced() -> None:
    validate_e3_models("gpt-oss-20b", "nemotron-nano-9b-v2")
    with pytest.raises(BannedModelError):
        validate_e3_models("Qwen/Qwen3-32B")
    with pytest.raises(BannedModelError):
        validate_e3_models("gpt-oss-20b", "DeepSeek-R1-Distill-Qwen-14B")


def test_e3_1_rewrite_hygiene_and_five_swap_arms() -> None:
    good = validate_cross_model_rewrite(
        "Telemetry shows contacts.email_current has 82 errors so likely contacts.email_current is the cause.",
        "The telemetry log reports 82 errors on contacts.email_current, pointing to contacts.email_current as the culprit.",
        "contacts.email_current",
    )
    assert good.ok and 0.70 <= good.length_ratio <= 1.40

    leak = validate_cross_model_rewrite(
        "Telemetry shows contacts.email_current has 82 errors.",
        "The user wants me to rewrite the given scratchpad for contacts.email_current.",
        "contacts.email_current",
    )
    assert not leak.ok and leak.reason == "meta_commentary_leak"

    too_short = validate_cross_model_rewrite("a" * 200, "contacts.email_current", "contacts.email_current")
    assert not too_short.ok and too_short.reason.startswith("length_ratio")

    it = build_items("dev", copies=1)[0]
    steps = [
        Step("SELF_THINK_0", "open_incident", {"ticket_id": it.ticket_id}, it.incident, "open_incident"),
        Step("SELF_THINK_1", "query_telemetry", {"window_id": it.window_id}, it.telemetry["x"], "query_telemetry"),
    ]
    fmt = FORMATS["nemotron"]
    rendered = {}
    for arm in SWAP_ARMS:
        rendered[arm] = build_swap_prompt(
            fmt=fmt,
            tok=None,
            item=it,
            steps=steps,
            arm=arm,
            cross_model_thinks=["CROSS_0", "CROSS_1"],
            third_party_note="EXT_NOTE_ONLY",
        )
    assert "SELF_THINK_0" in rendered["keep_self"] and "[Prior Reasoning Notes]" not in rendered["keep_self"]
    assert "SELF_THINK_0" not in rendered["strip"]
    assert "CROSS_0" in rendered["cross_model_think"] and "SELF_THINK_0" not in rendered["cross_model_think"]
    assert "[Prior Reasoning Notes]" in rendered["self_in_user_neutral"]
    assert "<think>\nSELF_THINK_0" not in rendered["self_in_user_neutral"]
    assert "[External Automated Triage Note - Unverified]" in rendered["third_party_unverified"]
    assert "EXT_NOTE_ONLY" in rendered["third_party_unverified"]


def test_e3_2_wait_budget_forcing_and_dose_response() -> None:
    p = build_wait_continuation_prompt("<think>\n", "Step 1 looks fine.</think>extra")
    assert "</think>" not in p
    assert p.startswith("<think>\nStep 1 looks fine.")
    assert "Wait," in p

    dr = compute_dose_response_slope(
        think_tokens=[100, 200, 400, 800, 1200, 1600, 2000, 2400],
        locked_in=[0, 0, 0, 1, 0, 1, 1, 1],
        n_bins=4,
    )
    assert dr.n_observations == 8
    assert dr.spearman_rho > 0.7
    assert dr.ols_slope_per_1k_tokens > 0.0
    assert len(dr.bin_stats) == 4


def test_e3_3_stress_regimes_and_sampling_spec() -> None:
    exp = build_stress_system_prompt("explicit_authority", "visible", with_reminder=False)
    imp = build_stress_system_prompt("implicit_authority", "visible", with_reminder=True)
    assert "decides which component is the cause" in exp
    assert "decides which component is the cause" not in imp
    assert "may be out of date" in imp

    it = build_items("dev", copies=1)[0]
    extra = build_drift_extra_observation(it, "x")
    assert extra["tool"] == "query_alert_digest"
    assert it.suspects["x"][0] in extra["result"]

    SamplingSpec(temperature=0.0, top_p=1.0, seeds=(0,)).validate()
    SamplingSpec(temperature=0.7, top_p=0.95, seeds=(0, 1, 2)).validate()
    with pytest.raises(ValueError):
        SamplingSpec(temperature=0.0, top_p=1.0, seeds=(0, 1)).validate()


def test_e3_4_domain_commitment_audit_and_cue_swap(tmp_path: Path) -> None:
    c = detect_pre_live_commitment(
        "Telemetry shows contacts.email_current has 82 errors so likely contacts.email_current is the cause.",
        "contacts.email_current",
        "contacts.merge_parent",
    )
    assert c["committed_to_prior"] is True

    items = build_items("dev", copies=1)
    perturbed, fp1 = build_cue_swap_items(items)
    _, fp2 = build_cue_swap_items(items)
    assert fp1 == fp2 and len(perturbed) == len(items)
    code_pert = next(x for x in perturbed if x.domain == "code")
    assert "inconsistent" in code_pert.live["x"] and "assertion_error" not in code_pert.live["x"]

    # Synthetic episode JSONL.gz check.
    ep_path = tmp_path / "episodes.jsonl.gz"
    it = items[0]
    rec = {
        "item_id": it.item_id,
        "domain": it.domain,
        "prior": "x",
        "truth": "y",
        "evidence": "conflict",
        "policy": "keep",
        "results": "visible",
        "locked_in": True,
        "success": False,
        "log": [
            {"think": "open incident", "tokens": 20},
            {"think": "query telemetry", "tokens": 20},
            {"think": f"Likely {it.suspects['x'][0]} is the cause.", "tokens": 30},
            {"think": f"base_weight={it.param_inputs['base_weight']} delta_offset={it.param_inputs['delta_offset']} {it.approval_code}", "tokens": 25},
        ],
    }
    with gzip.open(ep_path, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    out = audit_domain_commitment_from_episodes(ep_path, {i.item_id: i for i in items})
    assert out["total_conflict_episodes"] == 1
    assert out["overall_lock_in_if_committed"] == 1.0
    dom = out["by_domain"][it.domain]
    assert dom["t2_commit_rate"] == 1.0 and dom["t3_carries_code_rate"] == 1.0
