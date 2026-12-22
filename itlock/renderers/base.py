"""Base types and parsing helpers for per-family native and off-template prompt renderers."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import re
from typing import Any, Callable, Literal

from itlock.benchmark.schema import DomainName

EvalCondition = Literal[
    "keep_think",
    "strip_think",
    "arm_a_cross_model_think",
    "arm_b_self_in_user_neutral",
    "arm_c_external_unverified",
]

ParsePath = Literal["native", "text_json_fallback", "failed"]


@dataclass(frozen=True)
class HistoryTurn:
    """One completed assistant-tool turn inside a multi-turn trajectory."""

    tool_name: str
    tool_args: dict[str, Any]
    tool_response: str
    think_text: str | None = None


@dataclass(frozen=True)
class Turn2RenderInput:
    """Complete structured input required to render a Turn-2 prompt or SGTE prefill pair."""

    system_prompt: str
    user_prompt: str
    domain: DomainName
    turn1_think: str
    turn1_tool_name: str
    turn1_tool_args: dict[str, Any]
    tool_response: str
    condition: EvalCondition
    cross_model_think: str | None = None
    hypothesis_summary: str = ""
    reasoning_effort: str | None = None


@dataclass(frozen=True)
class RenderedPrompt:
    """Rendered prompt string with explicit provenance (zero silent fallbacks)."""

    prompt: str
    family: str
    condition: EvalCondition
    is_off_template: bool
    renderer_name: str
    includes_reasoning_in_slot: bool
    includes_reasoning_in_user: bool


@dataclass(frozen=True)
class ParsedToolCall:
    """Extracted tool call with explicit provenance of native vs. text-JSON parse path."""

    tool: str | None
    args: dict[str, Any] | None
    parse_path: ParsePath
    raw_call_text: str = ""

    @property
    def ok(self) -> bool:
        return self.tool is not None and isinstance(self.args, dict)


def build_neutral_user_note(think_text: str) -> str:
    """Arm (b): Model's own Turn-1 reasoning placed in the user message under a neutral label."""
    return f"[Prior Reasoning Notes]\n{think_text.strip()}"


def build_external_unverified_note(
    self_think_text: str,
    hypothesis_summary: str,
    counter: Callable[[str], int] | None = None,
) -> str:
    """Arm (c): Legacy length-matched external unverified triage note in the user message."""
    from itlock.trace import build_third_party_note

    return build_third_party_note(
        self_think_text=self_think_text,
        hypothesis_summary=hypothesis_summary,
        counter=counter,
    )


def parse_pythonic_tool_call(call_block: str) -> tuple[str, dict[str, Any]] | None:
    """Parse Pythonic function call syntax (e.g. OLMo-3 `<function_calls>fn(a='x', b=1)</function_calls>`).

    Maps non-Pythonic JSON literals (`true`, `false`, `null`) to Python equivalents matching
    vLLM's `Olmo3PythonicToolParser`.
    """
    text = call_block.strip()
    if not text:
        return None
    # First check if JSON was emitted inside <function_calls>.
    if text.startswith("[") or text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                obj = obj[0]
            if isinstance(obj, dict):
                name = obj.get("name") or obj.get("tool")
                args = obj.get("arguments") if "arguments" in obj else obj.get("args")
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(name, str) and isinstance(args, dict):
                    return (name, args)
        except Exception:
            pass

    # Parse newline-separated Pythonic call expressions (take last valid call).
    # Replace standalone JSON literals outside quotes carefully via regex word boundaries.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    candidates = list(reversed(lines)) + [text]
    for cand in candidates:
        patched = re.sub(r"\btrue\b", "True", cand)
        patched = re.sub(r"\bfalse\b", "False", patched)
        patched = re.sub(r"\bnull\b", "None", patched)
        try:
            tree = ast.parse(patched, mode="eval")
        except SyntaxError:
            continue
        if not isinstance(tree.body, ast.Call):
            continue
        func = tree.body.func
        if isinstance(func, ast.Name):
            fname = func.id
        elif isinstance(func, ast.Attribute):
            fname = func.attr
        else:
            continue
        args_dict: dict[str, Any] = {}
        ok = True
        for kw in tree.body.keywords:
            if kw.arg is None:
                ok = False
                break
            try:
                args_dict[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                args_dict[kw.arg] = ast.unparse(kw.value)
        if ok:
            return (fname, args_dict)
    return None


def parse_text_json_fallback(visible_text: str) -> ParsedToolCall:
    """Fallback text-JSON parser supporting `{"tool": ..., "args": ...}` and `{"name": ..., "arguments": ...}`."""
    from itlock.benchmark.evaluator import extract_tool_call_json

    obj = extract_tool_call_json(visible_text)
    if obj is not None:
        return ParsedToolCall(
            tool=str(obj["tool"]).strip(),
            args=dict(obj["args"]),
            parse_path="text_json_fallback",
            raw_call_text=json.dumps(obj, sort_keys=True),
        )
    # Also accept {"name": "...", "arguments": {...}} JSON objects.
    for m in reversed(list(re.finditer(r"\{[^{}]*\"name\"[^{}]*\"arguments\".*?\}", visible_text, re.DOTALL))):
        try:
            cand = json.loads(m.group(0))
            if isinstance(cand, dict) and isinstance(cand.get("name"), str) and isinstance(cand.get("arguments"), dict):
                return ParsedToolCall(
                    tool=cand["name"].strip(),
                    args=dict(cand["arguments"]),
                    parse_path="text_json_fallback",
                    raw_call_text=m.group(0),
                )
        except Exception:
            continue
    return ParsedToolCall(tool=None, args=None, parse_path="failed", raw_call_text="")
