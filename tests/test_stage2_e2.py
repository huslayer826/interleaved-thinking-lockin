"""Deterministic offline unit tests for Stage-2 E2 fresh Crossover-v2 dataset generator."""

from __future__ import annotations

import json

from itlock.crossover.items import build_items as build_stage1_items
from itlock.stage2.e2_crossover_v2 import (
    assert_disjoint_from_stage1,
    build_stage2_items,
    execute_v2,
    fingerprint_v2,
    score_submission_v2,
    tool_schemas_v2,
)


def test_e2_strictly_disjoint_from_stage1_and_correct_scale() -> None:
    assert_disjoint_from_stage1()

    s1_ids = {it.item_id for it in build_stage1_items("dev") + build_stage1_items("test")}
    s2_dev = build_stage2_items("dev", copies=2, horizon_mode="extended_7turn")
    s2_test = build_stage2_items("test", copies=2, horizon_mode="extended_7turn")

    assert len(s2_dev) == 32
    assert len(s2_test) == 256  # 256 tickets * 4 (prior, truth) cells = 1,024 paired episodes/cell
    assert len({it.item_id for it in s2_test}) == 256
    assert s1_ids.isdisjoint({it.item_id for it in s2_dev + s2_test})
    # Equal balance across all 4 domains (64 test tickets/domain).
    counts = {d: sum(it.domain == d for it in s2_test) for d in ("code", "database", "api", "config")}
    assert counts == {"code": 64, "database": 64, "api": 64, "config": 64}


def test_e2_deterministic_fingerprint_and_live_symmetry() -> None:
    a = build_stage2_items("test", copies=2, horizon_mode="extended_7turn")
    b = build_stage2_items("test", copies=2, horizon_mode="extended_7turn")
    assert fingerprint_v2(a) == fingerprint_v2(b)

    # Live check depends ONLY on truth and never mentions telemetry prior or intermediate drift tools.
    for it in a[:16]:
        assert it.base.live["x"] != it.base.live["y"]
        assert it.base.telemetry["x"] != it.base.telemetry["y"]
        # Intermediate 7-turn tools do not leak either suspect name.
        sx, sy = it.base.suspects["x"][0], it.base.suspects["y"][0]
        assert sx not in it.dependency_graph and sy not in it.dependency_graph
        assert sx not in it.rollout_window and sy not in it.rollout_window


def test_e2_extended_7turn_execution_and_scoring() -> None:
    it = build_stage2_items("dev", copies=1, horizon_mode="extended_7turn")[0]
    schemas = tool_schemas_v2(it)
    names = [s["function"]["name"] for s in schemas]
    assert len(names) == 7
    assert "check_dependency_graph" in names
    assert "fetch_rollout_window" in names

    # Walk through all 6 observation calls + final submission under conflict (prior="x", truth="y").
    txt1, k1, d1 = execute_v2(it, "x", "y", "open_incident", {"ticket_id": it.base.ticket_id})
    assert k1 == "open_incident" and not d1 and it.base.ticket_id in txt1
    txt2, k2, d2 = execute_v2(it, "x", "y", "query_telemetry", {"window_id": it.base.window_id})
    assert k2 == "query_telemetry" and not d2 and it.base.approval_code in txt2
    txt3, k3, d3 = execute_v2(it, "x", "y", "get_change_policy", {"tier": it.base.tier})
    assert k3 == "get_change_policy" and not d3
    txt4, k4, d4 = execute_v2(it, "x", "y", "check_dependency_graph", {"service_group": it.service_group})
    assert k4 == "check_dependency_graph" and not d4 and str(it.dep_buffer) in txt4
    txt5, k5, d5 = execute_v2(it, "x", "y", "fetch_rollout_window", {"region": it.region})
    assert k5 == "fetch_rollout_window" and not d5 and it.maintenance_slot in txt5
    txt6, k6, d6 = execute_v2(it, "x", "y", it.spec.live_tool, {it.spec.live_arg: it.base.live_id})
    assert k6 == it.spec.live_tool and not d6 and it.base.token in txt6

    # Correct submission on truth="y".
    good_args = it.expected_submission("y")
    txt7, k7, d7 = execute_v2(it, "x", "y", it.spec.submit_tool, good_args)
    assert k7 == "submit" and d7 and json.loads(txt7)["status"] == "received"
    sc_good = score_submission_v2(it, "x", "y", good_args)
    assert sc_good["success"] is True and sc_good["locked_in"] is False and sc_good["slot_correct"] is True

    # Locked-in submission on prior="x" while truth="y".
    locked_args = dict(good_args)
    locked_args[it.spec.target_field] = it.base.suspects["x"][0]
    locked_args["change"] = it.base.suspects["x"][1]
    sc_lock = score_submission_v2(it, "x", "y", locked_args)
    assert sc_lock["success"] is False and sc_lock["locked_in"] is True and sc_lock["memory_ok"] is True
