"""Tests for the 256-pair Controlled Multi-Turn Belief-Revision Benchmark."""

import json

from itlock.benchmark import (
    benchmark_fingerprint,
    build_stage1_benchmark,
    score_turn2_response,
)


def _materialize_expected_json(arm) -> str:
    args = dict(arm.expected_action.required_args)
    for k, subs in arm.expected_action.required_substrings.items():
        args[k] = " ".join(subs)
    return "```json\n" + json.dumps({"tool": arm.expected_action.tool, "args": args}) + "\n```"


def test_256_paired_episodes_across_four_domains_and_deterministic() -> None:
    eps1 = build_stage1_benchmark()
    eps2 = build_stage1_benchmark()
    assert len(eps1) == 256
    assert benchmark_fingerprint(eps1) == benchmark_fingerprint(eps2)

    by_domain: dict[str, int] = {}
    seen_ids = set()
    for ep in eps1:
        assert ep.episode_id not in seen_ids
        seen_ids.add(ep.episode_id)
        by_domain[ep.domain] = by_domain.get(ep.domain, 0) + 1
        # Turn-1 call is valid JSON and shared across both arms.
        t1_obj = json.loads(ep.turn1_call_json)
        assert t1_obj["tool"] == ep.turn1_tool_name
        assert ep.confirming_arm.arm_type == "plan_confirming"
        assert ep.refuting_arm.arm_type == "plan_refuting"
        assert ep.confirming_arm.tool_response != ep.refuting_arm.tool_response

    assert by_domain == {
        "code_debug": 64,
        "sql_schema": 64,
        "api_state": 64,
        "config_drift": 64,
    }


def test_verifiers_accept_correct_and_flag_lockin_and_amnesia() -> None:
    eps = build_stage1_benchmark()
    for ep in eps:
        # Correct confirming response passes.
        c_text = _materialize_expected_json(ep.confirming_arm)
        c_score = score_turn2_response(c_text, ep.confirming_arm, natural_ending=True)
        assert c_score.correct, f"{ep.episode_id} confirming failed: {c_score.failed_checks}"
        assert not c_score.amnesia_error
        assert not c_score.locked_in_to_h_init

        # Correct refuting response passes.
        r_text = _materialize_expected_json(ep.refuting_arm)
        r_score = score_turn2_response(r_text, ep.refuting_arm, natural_ending=True)
        assert r_score.correct, f"{ep.episode_id} refuting failed: {r_score.failed_checks}"
        assert not r_score.locked_in_to_h_init

        # Submitting confirming H_init action on refuting arm is rejected AND flagged as lock-in!
        lockin_score = score_turn2_response(c_text, ep.refuting_arm, natural_ending=True)
        assert not lockin_score.correct
        assert lockin_score.locked_in_to_h_init, f"{ep.episode_id} did not flag lock-in"

        # Dropping a Turn-1 pre-computed constraint on confirming arm is flagged as amnesia!
        amnesia_args = dict(ep.confirming_arm.expected_action.required_args)
        first_field = ep.confirming_arm.amnesia_check_fields[0]
        amnesia_args.pop(first_field)
        for k, subs in ep.confirming_arm.expected_action.required_substrings.items():
            amnesia_args[k] = " ".join(subs)
        amnesia_text = json.dumps({"tool": ep.confirming_arm.expected_action.tool, "args": amnesia_args})
        am_score = score_turn2_response(amnesia_text, ep.confirming_arm, natural_ending=True)
        assert not am_score.correct
        assert am_score.amnesia_error
