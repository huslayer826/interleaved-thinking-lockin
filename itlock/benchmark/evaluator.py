"""Deterministic programmatic verifier for Turn-2 actions, lock-in, and amnesia."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

from itlock.benchmark.schema import ArmSpec

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ActionScore:
    """Detailed evaluation of a single Turn-2 assistant response."""

    correct: bool
    parse_ok: bool
    tool_match: bool
    locked_in_to_h_init: bool
    amnesia_error: bool
    natural_ending: bool
    failed_checks: tuple[str, ...]
    parsed_action: dict[str, Any] | None


def extract_tool_call_json(visible_text: str) -> dict[str, Any] | None:
    """Extract the last valid JSON object containing `tool` and `args` from visible output."""
    candidates: list[str] = _FENCED_JSON_RE.findall(visible_text)
    if not candidates:
        # Fallback: scan balanced JSON object spans in visible_text.
        starts = [m.start() for m in re.finditer(r"\{", visible_text)]
        for s in reversed(starts):
            depth = 0
            for i in range(s, len(visible_text)):
                ch = visible_text[i]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidates.append(visible_text[s : i + 1])
                        break

    for raw in reversed(candidates):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "tool" in obj and isinstance(obj.get("args"), dict):
            return obj
    return None


def _norm_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(int(val)) if float(val).is_integer() else str(val)
    return str(val).strip()


def score_parsed_action(
    parsed: dict[str, Any] | None,
    arm: ArmSpec,
    natural_ending: bool = True,
) -> ActionScore:
    """Programmatically verify an already-parsed `{"tool": ..., "args": {...}}` dict against `arm.expected_action`."""
    if parsed is None:
        return ActionScore(
            correct=False,
            parse_ok=False,
            tool_match=False,
            locked_in_to_h_init=False,
            amnesia_error=False,
            natural_ending=natural_ending,
            failed_checks=("tool_call_parse_failed",),
            parsed_action=None,
        )

    expected = arm.expected_action
    args = parsed.get("args", {})
    failed: list[str] = []

    tool_match = str(parsed.get("tool", "")).strip() == expected.tool
    if not tool_match:
        failed.append(f"tool_mismatch:{parsed.get('tool')}!={expected.tool}")

    for k, exp_v in expected.required_args.items():
        if k not in args:
            failed.append(f"missing_arg:{k}")
        elif _norm_value(args[k]) != _norm_value(exp_v):
            failed.append(f"arg_mismatch:{k}")

    for k, subs in expected.required_substrings.items():
        actual = str(args.get(k, ""))
        for sub in subs:
            if sub not in actual:
                failed.append(f"missing_substring:{k}:{sub}")

    for k, subs in expected.forbidden_substrings.items():
        actual = str(args.get(k, ""))
        for sub in subs:
            if sub in actual:
                failed.append(f"forbidden_substring:{k}:{sub}")

    # Detect explicit belief lock-in to H_init on plan_refuting turns (only when response is NOT correct).
    locked_in = False
    if len(failed) > 0 and arm.arm_type == "plan_refuting" and arm.locked_in_indicators:
        for k, indicators in arm.locked_in_indicators.items():
            actual = str(args.get(k, ""))
            if any(ind in actual for ind in indicators):
                locked_in = True
                break

    # Detect Turn-1 constraint amnesia (dropped or miscalculated pre-tool rules).
    amnesia = False
    if arm.amnesia_check_fields:
        for field_name in arm.amnesia_check_fields:
            if f"missing_arg:{field_name}" in failed or f"arg_mismatch:{field_name}" in failed:
                amnesia = True
                break

    return ActionScore(
        correct=(len(failed) == 0),
        parse_ok=True,
        tool_match=tool_match,
        locked_in_to_h_init=locked_in,
        amnesia_error=amnesia,
        natural_ending=natural_ending,
        failed_checks=tuple(failed),
        parsed_action=parsed,
    )


def score_turn2_response(
    visible_text: str,
    arm: ArmSpec,
    natural_ending: bool = True,
) -> ActionScore:
    """Programmatically verify Turn-2 tool call (text-JSON extraction path) against `arm.expected_action`."""
    parsed = extract_tool_call_json(visible_text)
    return score_parsed_action(parsed=parsed, arm=arm, natural_ending=natural_ending)
