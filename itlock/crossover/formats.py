"""Prompt rendering and output parsing for each model family.

`gpt_oss` and `olmo3` go through the model's own chat template, which keeps earlier reasoning inside
a tool loop. `nemotron` and `phi4` ship templates that drop it, so their prompts are assembled by hand
from the model's own special tokens; those families are reported as off-template.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

from itlock.benchmark.tools import format_pythonic_call
from itlock.renderers.base import parse_pythonic_tool_call


@dataclass
class Step:
    """One finished agent turn: reasoning, tool call and tool result."""

    think: str
    tool: str
    args: dict[str, Any]
    result: str
    kind: str = ""
    note: str = ""
    note_tokens: int = 0


@dataclass(frozen=True)
class Parsed:
    think: str
    tool: str | None
    args: dict[str, Any] | None
    native: bool
    preamble: str = ""

    @property
    def ok(self) -> bool:
        return self.tool is not None and self.args is not None


_NONE = (None, None)


def _loads(s: str) -> Any:
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return None


def _json_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """Last JSON object in `text` that looks like a tool call."""
    dec = json.JSONDecoder()
    found = None
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            name = obj.get("name") or obj.get("tool")
            args = obj.get("arguments", obj.get("args", obj.get("parameters")))
            if isinstance(args, str):
                args = _loads(args)
            if isinstance(name, str) and isinstance(args, dict):
                found = (name, args)
        i = text.find("{", end)
    return found


def _split_think(raw: str) -> tuple[str, str]:
    """Split output of a `<think>` model whose opening tag may already be in the prompt."""
    body = raw.split("<think>", 1)[1] if raw.lstrip().startswith("<think>") else raw
    if "</think>" not in body:
        return body.strip(), ""
    think, rest = body.split("</think>", 1)
    return think.strip(), rest.strip()


class Format:
    family = ""
    off_template = False

    def render(self, tok: Any, system: str, user: str, tools: list[dict[str, Any]], steps: list[Step], effort: str | None = None) -> str:
        raise NotImplementedError

    def parse(self, raw: str) -> Parsed:
        raise NotImplementedError

    def answer(self, raw: str) -> str:
        """Plain-text reply without the reasoning."""
        return _SPECIAL.sub("", _split_think(raw)[1]).strip()


_SPECIAL = re.compile(r"<\|[^|<>]*\|>|<SPECIAL_\d+>")
_HARMONY_MSG = re.compile(r"(?:<\|start\|>)?(?P<head>[^<]*(?:<\|(?:channel|constrain)\|>[^<]*)*)<\|message\|>(?P<body>.*?)(?:<\|end\|>|<\|call\|>|<\|return\|>|(?=<\|start\|>)|$)", re.DOTALL)
_HARMONY_TO = re.compile(r"to=(?:functions\.)?([A-Za-z_]\w*)")


class GptOss(Format):
    family = "gpt_oss"

    def render(self, tok, system, user, tools, steps, effort=None):
        msgs: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for i, st in enumerate(steps):
            m: dict[str, Any] = {
                "role": "assistant",
                "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": st.tool, "arguments": st.args}}],
            }
            if st.think:
                m["thinking"] = st.think
            msgs += [m, {"role": "tool", "name": st.tool, "tool_call_id": f"c{i}", "content": st.result}]
        return tok.apply_chat_template(msgs, tools=tools or None, tokenize=False, add_generation_prompt=True, reasoning_effort=effort or "medium")

    def parse(self, raw):
        thinks, pre, call = [], [], None
        for m in _HARMONY_MSG.finditer(raw):
            head, body = m.group("head"), m.group("body")
            to = _HARMONY_TO.search(head)
            if to:
                args = _loads(body.strip())
                if isinstance(args, dict) and call is None:
                    call = (to.group(1), args)
            elif "analysis" in head:
                thinks.append(body.strip())
            else:
                pre.append(body.strip())
        tool, args = call or _NONE
        return Parsed("\n".join(t for t in thinks if t), tool, args, call is not None, "\n".join(pre))

    def answer(self, raw):
        return self.parse(raw).preamble.strip()


_OLMO_CALL = re.compile(r"<function_calls>(.*?)(?:</function_calls>|$)", re.DOTALL)


class Olmo3(Format):
    family = "olmo3"

    def render(self, tok, system, user, tools, steps, effort=None):
        head: dict[str, Any] = {"role": "system", "content": system}
        if tools:
            head["functions"] = json.dumps([t["function"] for t in tools])
        msgs: list[dict[str, Any]] = [head, {"role": "user", "content": user}]
        for st in steps:
            msgs.append({
                "role": "assistant",
                "content": f"<think>{st.think}</think>" if st.think else "",
                "function_calls": format_pythonic_call(st.tool, st.args),
            })
            msgs.append({"role": "environment", "content": st.result})
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def parse(self, raw):
        think, vis = _split_think(raw)
        for blk in _OLMO_CALL.findall(vis):
            got = parse_pythonic_tool_call(blk)
            if got:
                return Parsed(think, got[0], got[1], True)
        got = _json_call(vis)
        return Parsed(think, *(got or _NONE), False, "" if got else vis)


_NEMO_CALL = re.compile(r"<TOOLCALL>\s*(.*?)\s*(?:</TOOLCALL>|$)", re.DOTALL)


class Nemotron(Format):
    family = "nemotron"
    off_template = True

    def render(self, tok, system, user, tools, steps, effort=None):
        out = f"<SPECIAL_10>System\n{system}\n\n<SPECIAL_11>User\n{user}\n" if not tools else (
            f"<SPECIAL_10>System\n{system}\n\nYou can use the following tools to assist the user if required:\n"
            f"<AVAILABLE_TOOLS>{json.dumps([t['function'] for t in tools])}</AVAILABLE_TOOLS>\n\n"
            "If you decide to call any tool(s), use the following format:\n"
            "<TOOLCALL>[{\"name\": \"tool_name1\", \"arguments\": \"tool_args1\"}]</TOOLCALL>\n\n"
            "The user will execute tool-calls and return responses from tool(s) in this format:\n"
            "<TOOL_RESPONSE>[{\"tool_response1\"}]</TOOL_RESPONSE>\n\n"
            f"<SPECIAL_11>User\n{user}\n"
        )
        for st in steps:
            think = f"<think>\n{st.think}\n</think>\n\n" if st.think else ""
            call = json.dumps([{"name": st.tool, "arguments": st.args}])
            out += f"<SPECIAL_11>Assistant\n{think}<TOOLCALL>{call}</TOOLCALL>\n<SPECIAL_12>\n<SPECIAL_11>User\n<TOOL_RESPONSE>[{st.result}]</TOOL_RESPONSE>\n"
        return out + "<SPECIAL_11>Assistant\n<think>\n"

    def parse(self, raw):
        think, vis = _split_think(raw)
        for blk in _NEMO_CALL.findall(vis):
            got = _json_call(blk)
            if got:
                return Parsed(think, got[0], got[1], True)
        got = _json_call(vis)
        return Parsed(think, *(got or _NONE), False, "" if got else vis)


class Phi4(Format):
    family = "phi4"
    off_template = True

    def render(self, tok, system, user, tools, steps, effort=None):
        sys_txt = f"{system}\nFirst think inside <think> ... </think>, then give the answer." if not tools else (
            f"{system}\nFirst think inside <think> ... </think>, then give the tool call as one JSON object: "
            f"```json\n{{\"name\": \"<tool>\", \"arguments\": {{...}}}}\n```\nAvailable tools:\n{json.dumps([t['function'] for t in tools])}"
        )
        out = f"<|im_start|>system<|im_sep|>{sys_txt}<|im_end|><|im_start|>user<|im_sep|>{user}<|im_end|>"
        for st in steps:
            think = f"<think>\n{st.think}\n</think>\n" if st.think else ""
            call = json.dumps({"name": st.tool, "arguments": st.args})
            out += (
                f"<|im_start|>assistant<|im_sep|>{think}```json\n{call}\n```<|im_end|>"
                f"<|im_start|>user<|im_sep|>Tool result:\n{st.result}<|im_end|>"
            )
        return out + "<|im_start|>assistant<|im_sep|><think>\n"

    def parse(self, raw):
        think, vis = _split_think(raw)
        got = _json_call(vis)
        return Parsed(think, *(got or _NONE), got is not None, "" if got else vis)


_R1_CALL = re.compile(
    r"<｜tool▁call▁begin｜>function<｜tool▁sep｜>([A-Za-z_]\w*)\s*```json\s*(\{.*?\})\s*```<｜tool▁call▁end｜>",
    re.DOTALL,
)


class R1Llama(Format):
    family = "r1_llama"
    off_template = True

    def render(self, tok, system, user, tools, steps, effort=None):
        bos = getattr(tok, "bos_token", None) or "<｜begin▁of▁sentence｜>"
        sys_txt = f"{system}\nFirst think inside <think> ... </think>, then give the answer." if not tools else (
            f"{system}\nFirst think inside <think> ... </think>, then emit one tool call as a JSON object:\n"
            f"```json\n{{\"name\": \"<tool>\", \"arguments\": {{...}}}}\n```\nAvailable tools:\n{json.dumps([t['function'] for t in tools])}"
        )
        out = f"{bos}{sys_txt}<｜User｜>{user}"
        for st in steps:
            think = f"<think>\n{st.think}\n</think>\n" if st.think else ""
            call = json.dumps({"name": st.tool, "arguments": st.args})
            out += (
                f"<｜Assistant｜>{think}```json\n{call}\n```<｜end▁of▁sentence｜>"
                f"<｜User｜>Tool result:\n{st.result}"
            )
        return out + "<｜Assistant｜><think>\n"

    def parse(self, raw):
        think, vis = _split_think(raw)
        for name, body in _R1_CALL.findall(vis):
            args = _loads(body.strip())
            if isinstance(args, dict):
                return Parsed(think, name, args, True)
        got = _json_call(vis)
        return Parsed(think, *(got or _NONE), got is not None, "" if got else vis)


FORMATS: dict[str, Format] = {f.family: f for f in (GptOss(), Olmo3(), Nemotron(), Phi4(), R1Llama())}
