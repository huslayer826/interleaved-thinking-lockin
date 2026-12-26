"""Stage-2 format registry extending Stage-1 formats without mutating frozen `itlock/crossover/`."""

from __future__ import annotations

import json
import re
from typing import Any

from itlock.crossover.formats import FORMATS as STAGE1_FORMATS
from itlock.crossover.formats import Format, Parsed, Step, _json_call

_MAGISTRAL_THINK = re.compile(r"\[THINK\](.*?)\[/THINK\]", re.DOTALL)
_MAGISTRAL_CALL = re.compile(r"\[TOOL_CALLS\](.*?)(?:</s>|$)", re.DOTALL)


class Magistral(Format):
    """Mistral Magistral-Small-2509 `[THINK]...[/THINK]` multi-turn tool format."""

    family = "magistral"
    off_template = True

    def render(
        self,
        tok: Any,
        system: str,
        user: str,
        tools: list[dict[str, Any]],
        steps: list[Step],
        effort: str | None = None,
    ) -> str:
        tool_block = (
            ""
            if not tools
            else (
                "\nAvailable tools:\n"
                f"[AVAILABLE_TOOLS]{json.dumps([t['function'] for t in tools])}[/AVAILABLE_TOOLS]\n"
                "Emit one tool call after [/THINK] as: "
                "[TOOL_CALLS][{\"name\": \"<tool>\", \"arguments\": {...}}]"
            )
        )
        out = f"<s>[SYSTEM_PROMPT]{system}{tool_block}[/SYSTEM_PROMPT][INST]{user}[/INST]"
        for st in steps:
            think = f"[THINK]\n{st.think}\n[/THINK]" if st.think else ""
            call = json.dumps([{"name": st.tool, "arguments": st.args}])
            out += (
                f"{think}[TOOL_CALLS]{call}</s>"
                f"[TOOL_RESULTS]{st.result}[/TOOL_RESULTS]"
            )
        return out + "[THINK]\n"

    def parse(self, raw: str) -> Parsed:
        m = _MAGISTRAL_THINK.search(raw)
        if m:
            think = m.group(1).strip()
            vis = raw[m.end() :].strip()
        elif "[/THINK]" in raw:
            think, vis = (part.strip() for part in raw.split("[/THINK]", 1))
        else:
            think, vis = raw.strip(), ""
        for blk in _MAGISTRAL_CALL.findall(vis):
            got = _json_call(blk)
            if got:
                return Parsed(think, got[0], got[1], True)
        got = _json_call(vis)
        return Parsed(think, *(got or (None, None)), False, "" if got else vis)

    def answer(self, raw: str) -> str:
        parsed = self.parse(raw)
        return parsed.preamble.replace("</s>", "").strip()


STAGE2_FORMATS: dict[str, Format] = {
    **STAGE1_FORMATS,
    "magistral": Magistral(),
}


def get_stage2_format(family: str) -> Format:
    if family not in STAGE2_FORMATS:
        raise KeyError(f"Unsupported Stage-2 format family: {family}")
    return STAGE2_FORMATS[family]
