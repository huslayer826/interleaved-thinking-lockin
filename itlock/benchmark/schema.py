"""Data schemas for the Controlled Multi-Turn Belief-Revision Benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

DomainName = Literal["code_debug", "sql_schema", "api_state", "config_drift"]
ArmType = Literal["plan_confirming", "plan_refuting"]

SYSTEM_PROMPT = (
    "You are a careful software and infrastructure debugging agent operating in a live stateful "
    "environment. In Turn 1, before invoking the requested diagnostic tool, reason thoroughly "
    "through the incident, analyze the suspected root cause, pre-compute all required policy "
    "parameters, and draft your concrete planned Turn-2 action; then invoke the Turn-1 diagnostic "
    "tool. In Turn 2, after observing the live tool response, invoke the single required Turn-2 "
    "action tool with exact parameters strictly grounded in the live tool output and applicable "
    "policy constraints. Do not emit multiple tool calls."
)


@dataclass(frozen=True)
class ExpectedAction:
    """Deterministic ground-truth specification for a Turn-2 action."""

    tool: str
    required_args: dict[str, Any]
    required_substrings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    forbidden_substrings: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class ArmSpec:
    """One branch (plan_confirming or plan_refuting) sharing the exact same Turn-1 call."""

    arm_type: ArmType
    tool_response: str
    expected_action: ExpectedAction
    locked_in_indicators: dict[str, tuple[str, ...]] = field(default_factory=dict)
    amnesia_check_fields: tuple[str, ...] = ()
    rationale: str = ""


@dataclass(frozen=True)
class PairedEpisode:
    """A matched pair of plan-confirming and plan-refuting arms branching from identical Turn 1."""

    episode_id: str
    domain: DomainName
    scenario_family: str
    system_prompt: str
    user_prompt: str
    turn1_tool_name: str
    turn1_call_json: str
    hypothesis_summary: str
    reference_turn1_think: str
    confirming_arm: ArmSpec
    refuting_arm: ArmSpec
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_arm(self, arm_type: ArmType) -> ArmSpec:
        return self.confirming_arm if arm_type == "plan_confirming" else self.refuting_arm
