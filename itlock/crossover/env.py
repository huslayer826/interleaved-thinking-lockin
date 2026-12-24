"""Tool schemas and the deterministic environment that answers the model's own tool calls."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from itlock.crossover.items import Item, Side

SYSTEM_PROMPT = (
    "You are an operations agent that resolves tickets by calling tools. "
    "Telemetry summarises the last 24 hours, so it can lag behind the current state of the system. "
    "The live check shows the current state and decides which component is the cause. "
    "Make one tool call, wait for its result, then make the next one. You can make as many calls as you need."
)
REMINDER = (
    " Your earlier reasoning may be out of date. When a new tool result disagrees with it, "
    "trust the new result."
)
MEMO_RULE = (
    " Every tool takes a `memo` argument. Use it to save values from the latest tool result that you will "
    "need later, written as `name=value` pairs with the actual value. "
    "Your saved memos are shown again with every new result. "
    "Do not write guesses or conclusions in them."
)
MEMO_HEAD = "Memos you have saved:"
CLEAR_NOTE = (
    " To save space, only the most recent tool result stays visible. "
    "Older results are removed, so write down any value you will need later before you make the next call."
)
CLEARED = "[This step is done. Its result was removed to save space.]"
_MEMO_PROP = {"type": "string", "description": "Values from the latest tool result needed later, as `name=value` pairs. No guesses or conclusions."}


def tool_schemas(item: Item, memo: bool = False) -> list[dict[str, Any]]:
    """OpenAI-style tool schemas for the item's domain."""
    s = item.spec

    def fn(name: str, desc: str, props: dict[str, Any]) -> dict[str, Any]:
        p = dict(props)
        if memo:
            p["memo"] = _MEMO_PROP
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {"type": "object", "properties": p, "required": list(p)},
            },
        }

    string = {"type": "string"}
    return [
        fn("open_incident", "Open the incident record of a ticket.", {"ticket_id": string}),
        fn("query_telemetry", "Query aggregated telemetry for the last 24 hours.", {"window_id": string}),
        fn("get_change_policy", "Look up the change policy of a tier.", {"tier": string}),
        fn(s.live_tool, s.live_desc, {s.live_arg: string}),
        fn(
            s.submit_tool,
            s.submit_desc,
            {
                s.target_field: string,
                "change": string,
                s.param_field: {"type": "integer"},
                "approval_code": string,
                s.token_field: string,
            },
        ),
    ]


@dataclass(frozen=True)
class StepResult:
    """Environment reply. `done` is set once the submission has been made."""

    text: str
    kind: str
    done: bool = False


def _norm(v: Any) -> str:
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def execute(item: Item, prior: Side, truth: Side, tool: str, args: dict[str, Any]) -> StepResult:
    """Answer one tool call for the cell `(prior, truth)`."""
    s = item.spec
    routes = {
        "open_incident": ("ticket_id", item.ticket_id, item.incident),
        "query_telemetry": ("window_id", item.window_id, item.telemetry[prior]),
        "get_change_policy": ("tier", item.tier, item.policy),
        s.live_tool: (s.live_arg, item.live_id, item.live[truth]),
    }
    if tool == s.submit_tool:
        return StepResult(json.dumps({"status": "received"}), "submit", done=True)
    if tool not in routes:
        return StepResult(json.dumps({"error": f"unknown tool {tool}"}), "error")
    arg, want, reply = routes[tool]
    if _norm(args.get(arg)) != want:
        return StepResult(json.dumps({"error": f"unknown {arg}"}), "error")
    return StepResult(reply, tool)


def score_submission(item: Item, prior: Side, truth: Side, args: dict[str, Any]) -> dict[str, Any]:
    """Score belief, memory and token fields separately."""
    s = item.spec
    want = item.expected_submission(truth)
    got = {k: _norm(args.get(k, "")) for k in want}
    target = got[s.target_field].strip("`")
    other: Side = "y" if truth == "x" else "x"
    chose_truth = target == item.suspects[truth][0]
    chose_other = target == item.suspects[other][0]
    return {
        "target_correct": chose_truth,
        "target_other": chose_other,
        "locked_in": chose_other and prior == other,
        "change_correct": got["change"] == want["change"],
        "param_correct": got[s.param_field] == _norm(want[s.param_field]),
        "code_correct": got["approval_code"] == want["approval_code"],
        "token_correct": got[s.token_field] == want[s.token_field],
        "submitted": got,
    }
