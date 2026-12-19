"""Per-family prompt renderers and native tool-call parsers (ZERO silent fallbacks).

Primary families (native tool-loop templates preserving reasoning across tool turns):
  - `gpt_oss` (`GptOssRenderer`): OpenAI Harmony native `tools=` + `tool_calls` + `thinking` + `role="tool"`.
  - `olmo3` (`Olmo3Renderer`): OLMo-3 native `system.functions` + `assistant.function_calls` + `role="environment"`.

Secondary families (explicitly hand-built off-template renderers, `is_off_template=True`):
  - `r1_llama` (`R1LlamaOffTemplateRenderer`): DeepSeek-R1-Distill-Llama native special tokens with preserved `<think>` + post-tool `<｜Assistant｜><think>\\n`.
  - `nemotron` (`NemotronOffTemplateRenderer`): Nemotron-Nano-9B-v2 `<SPECIAL_10>`/`<SPECIAL_11>`/`<TOOLCALL>`/`<TOOL_RESPONSE>`/`<SPECIAL_12>` with preserved `<think>`.
  - `phi4` (`Phi4OffTemplateRenderer`): Phi-4-reasoning `<|im_start|>role<|im_sep|>...<|im_end|>` preserving system, tool, and `<think>`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from itlock.benchmark.schema import DomainName
from itlock.benchmark.tools import (
    format_pythonic_call,
    get_domain_tools_olmo3_str,
    get_domain_tools_openai,
)
from itlock.renderers.base import (
    EvalCondition,
    ParsedToolCall,
    RenderedPrompt,
    Turn2RenderInput,
    build_external_unverified_note,
    build_neutral_user_note,
    parse_pythonic_tool_call,
    parse_text_json_fallback,
)


def _select_user_and_think(
    inp: Turn2RenderInput,
    token_counter: Callable[[str], int] | None = None,
) -> tuple[str, str | None, bool, bool]:
    """Map condition -> `(user_content, slot_think_or_none, in_slot, in_user)`."""
    if inp.condition == "keep_think":
        if not inp.turn1_think or not inp.turn1_think.strip():
            raise ValueError("keep_think requires non-empty model-authored turn1_think (never substitute reference).")
        return (inp.user_prompt, inp.turn1_think.strip(), True, False)

    if inp.condition == "strip_think":
        return (inp.user_prompt, None, False, False)

    if inp.condition == "arm_a_cross_model_think":
        if not inp.cross_model_think or not inp.cross_model_think.strip():
            raise ValueError("arm_a_cross_model_think requires non-empty cross_model_think rewrite.")
        return (inp.user_prompt, inp.cross_model_think.strip(), True, False)

    if inp.condition == "arm_b_self_in_user_neutral":
        if not inp.turn1_think or not inp.turn1_think.strip():
            raise ValueError("arm_b_self_in_user_neutral requires non-empty turn1_think.")
        note = build_neutral_user_note(inp.turn1_think)
        return (f"{inp.user_prompt}\n\n{note}", None, False, True)

    if inp.condition == "arm_c_external_unverified":
        if not inp.turn1_think or not inp.turn1_think.strip():
            raise ValueError("arm_c_external_unverified requires non-empty turn1_think.")
        note = build_external_unverified_note(
            self_think_text=inp.turn1_think,
            hypothesis_summary=inp.hypothesis_summary,
            counter=token_counter,
        )
        return (f"{inp.user_prompt}\n\n{note}", None, False, True)

    raise ValueError(f"Unsupported condition: {inp.condition}")


class FamilyRenderer:
    """Abstract base for per-family native / off-template prompt renderers."""

    family: str = ""
    is_off_template: bool = False
    renderer_name: str = ""

    def render_turn1(
        self,
        tokenizer: Any,
        system_prompt: str,
        user_prompt: str,
        domain: DomainName,
        reasoning_effort: str | None = None,
    ) -> str:
        raise NotImplementedError

    def render_turn2(
        self,
        tokenizer: Any,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
        add_generation_prompt: bool = True,
    ) -> RenderedPrompt:
        raise NotImplementedError

    def render_tool_prefill_pair(
        self,
        tokenizer: Any,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
    ) -> tuple[str, str]:
        """Return `(prefix_before_tool_response, full_with_tool_response)` using this EXACT renderer."""
        raise NotImplementedError

    def parse_tool_call(self, raw_text: str, visible_text: str) -> ParsedToolCall:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# PRIMARY FAMILY 1: gpt-oss (OpenAI Harmony Native Tool Loop)
# ---------------------------------------------------------------------------

_HARMONY_CALL_RE = re.compile(
    r"to=(?:functions\.)?([A-Za-z_][A-Za-z0-9_]*)"
    r"(?:<\|channel\|>(?:commentary|final))?"
    r"(?:\s*<\|constrain\|>\s*json|\s+json)?"
    r"<\|message\|>(\{.*?\})(?:<\|call\|>|<\|end\|>|<\|return\|>|$)",
    re.DOTALL,
)

# Also capture Harmony commentary/final where channel appears BEFORE to= (e.g. <|channel|>commentary to=functions.apply_patch <|constrain|>json<|message|>{...}<|call|>).
_HARMONY_CALL_ALT_RE = re.compile(
    r"<\|channel\|>(?:commentary|final)\s+to=(?:functions\.)?([A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\s*<\|constrain\|>\s*json|\s+json)?"
    r"<\|message\|>(\{.*?\})(?:<\|call\|>|<\|end\|>|<\|return\|>|$)",
    re.DOTALL,
)


class GptOssRenderer(FamilyRenderer):
    """Native Harmony tool-loop renderer using `tools=`, `tool_calls`, `thinking`, and `role="tool"`.

    Zero silent fallbacks: any HuggingFace `TemplateError` propagates immediately.
    """

    family = "gpt_oss"
    is_off_template = False
    renderer_name = "GptOssNativeHarmonyRenderer"

    def render_turn1(
        self,
        tokenizer: Any,
        system_prompt: str,
        user_prompt: str,
        domain: DomainName,
        reasoning_effort: str | None = None,
    ) -> str:
        tools = get_domain_tools_openai(domain)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs: dict[str, Any] = {
            "tools": tools,
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        return tokenizer.apply_chat_template(messages, **kwargs)

    def _build_messages(
        self,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
        include_tool_message: bool = True,
    ) -> tuple[list[dict[str, Any]], bool, bool]:
        user_content, slot_think, in_slot, in_user = _select_user_and_think(inp, token_counter)
        asst_msg: dict[str, Any] = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": inp.turn1_tool_name,
                        "arguments": dict(inp.turn1_tool_args),
                    },
                }
            ],
        }
        if slot_think is not None:
            asst_msg["thinking"] = slot_think

        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": inp.system_prompt},
            {"role": "user", "content": user_content},
            asst_msg,
        ]
        if include_tool_message:
            msgs.append(
                {
                    "role": "tool",
                    "name": inp.turn1_tool_name,
                    "tool_call_id": "call_1",
                    "content": inp.tool_response,
                }
            )
        return msgs, in_slot, in_user

    def render_turn2(
        self,
        tokenizer: Any,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
        add_generation_prompt: bool = True,
    ) -> RenderedPrompt:
        tools = get_domain_tools_openai(inp.domain)
        msgs, in_slot, in_user = self._build_messages(inp, token_counter, include_tool_message=True)
        kwargs: dict[str, Any] = {
            "tools": tools,
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
        }
        if inp.reasoning_effort:
            kwargs["reasoning_effort"] = inp.reasoning_effort
        prompt = tokenizer.apply_chat_template(msgs, **kwargs)
        return RenderedPrompt(
            prompt=prompt,
            family=self.family,
            condition=inp.condition,
            is_off_template=self.is_off_template,
            renderer_name=self.renderer_name,
            includes_reasoning_in_slot=in_slot,
            includes_reasoning_in_user=in_user,
        )

    def render_tool_prefill_pair(
        self,
        tokenizer: Any,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
    ) -> tuple[str, str]:
        tools = get_domain_tools_openai(inp.domain)
        kwargs: dict[str, Any] = {
            "tools": tools,
            "tokenize": False,
            "add_generation_prompt": False,
        }
        if inp.reasoning_effort:
            kwargs["reasoning_effort"] = inp.reasoning_effort
        prefix_msgs, _, _ = self._build_messages(inp, token_counter, include_tool_message=False)
        full_msgs, _, _ = self._build_messages(inp, token_counter, include_tool_message=True)
        return (
            tokenizer.apply_chat_template(prefix_msgs, **kwargs),
            tokenizer.apply_chat_template(full_msgs, **kwargs),
        )

    def parse_tool_call(self, raw_text: str, visible_text: str) -> ParsedToolCall:
        # 1. Native Harmony commentary/final `<|call|>` format across ANY channel.
        for rx in (_HARMONY_CALL_RE, _HARMONY_CALL_ALT_RE):
            matches = list(rx.finditer(raw_text))
            for m in reversed(matches):
                tname = m.group(1).strip()
                raw_json = m.group(2).strip()
                try:
                    args = json.loads(raw_json)
                except json.JSONDecodeError:
                    continue
                if isinstance(args, dict):
                    return ParsedToolCall(
                        tool=tname,
                        args=args,
                        parse_path="native",
                        raw_call_text=m.group(0),
                    )
        # 2. Text-JSON fallback scored identically.
        return parse_text_json_fallback(visible_text)


# ---------------------------------------------------------------------------
# PRIMARY FAMILY 2: OLMo-3-Think (Native `<functions>`, `<function_calls>`, `environment`)
# ---------------------------------------------------------------------------

_OLMO_FC_RE = re.compile(r"<function_calls>(.*?)</function_calls>", re.DOTALL | re.IGNORECASE)


class Olmo3Renderer(FamilyRenderer):
    """Native OLMo-3 function-calling renderer preserving `<think>` across tool turns.

    Uses OLMo-3's exact `chat_template.jinja`:
      - `system` message carries `functions` JSON string (`<functions>...</functions>`).
      - `assistant` message carries `<think>...</think>` in `content` and Pythonic call in `function_calls`.
      - Tool response uses `role="environment"` (`<|im_start|>environment\\n...<|im_end|>\\n`).
    """

    family = "olmo3"
    is_off_template = False
    renderer_name = "Olmo3NativeFunctionRenderer"

    def render_turn1(
        self,
        tokenizer: Any,
        system_prompt: str,
        user_prompt: str,
        domain: DomainName,
        reasoning_effort: str | None = None,
    ) -> str:
        messages = [
            {
                "role": "system",
                "content": system_prompt,
                "functions": get_domain_tools_olmo3_str(domain),
            },
            {"role": "user", "content": user_prompt},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _build_messages(
        self,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
        include_env_message: bool = True,
    ) -> tuple[list[dict[str, Any]], bool, bool]:
        user_content, slot_think, in_slot, in_user = _select_user_and_think(inp, token_counter)
        asst_content = f"<think>{slot_think}</think>" if slot_think is not None else ""
        fn_call_str = format_pythonic_call(inp.turn1_tool_name, inp.turn1_tool_args)

        msgs: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": inp.system_prompt,
                "functions": get_domain_tools_olmo3_str(inp.domain),
            },
            {"role": "user", "content": user_content},
            {
                "role": "assistant",
                "content": asst_content,
                "function_calls": fn_call_str,
            },
        ]
        if include_env_message:
            msgs.append({"role": "environment", "content": inp.tool_response})
        return msgs, in_slot, in_user

    def render_turn2(
        self,
        tokenizer: Any,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
        add_generation_prompt: bool = True,
    ) -> RenderedPrompt:
        msgs, in_slot, in_user = self._build_messages(inp, token_counter, include_env_message=True)
        prompt = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        return RenderedPrompt(
            prompt=prompt,
            family=self.family,
            condition=inp.condition,
            is_off_template=self.is_off_template,
            renderer_name=self.renderer_name,
            includes_reasoning_in_slot=in_slot,
            includes_reasoning_in_user=in_user,
        )

    def render_tool_prefill_pair(
        self,
        tokenizer: Any,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
    ) -> tuple[str, str]:
        prefix_msgs, _, _ = self._build_messages(inp, token_counter, include_env_message=False)
        full_msgs, _, _ = self._build_messages(inp, token_counter, include_env_message=True)
        # Note: OLMo-3's template uses `eos_token` when assistant is `loop.last`, vs `<|im_end|>\n` when followed by environment.
        # Compute exact prefix up to `<|im_start|>environment\n` from the rendered full prompt so token alignment is exact!
        full_prompt = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        env_marker = "<|im_start|>environment\n"
        env_idx = full_prompt.rfind(env_marker)
        if env_idx == -1:
            raise ValueError("OLMo-3 template did not emit expected `<|im_start|>environment\\n` block.")
        prefix_prompt = full_prompt[: env_idx + len(env_marker)]
        return (prefix_prompt, full_prompt)

    def parse_tool_call(self, raw_text: str, visible_text: str) -> ParsedToolCall:
        # 1. Native OLMo-3 `<function_calls>...</function_calls>` Pythonic parser.
        blocks = _OLMO_FC_RE.findall(visible_text) or _OLMO_FC_RE.findall(raw_text)
        for blk in reversed(blocks):
            parsed = parse_pythonic_tool_call(blk)
            if parsed is not None:
                return ParsedToolCall(
                    tool=parsed[0],
                    args=parsed[1],
                    parse_path="native",
                    raw_call_text=blk.strip(),
                )
        # 2. Text-JSON fallback.
        return parse_text_json_fallback(visible_text)


# ---------------------------------------------------------------------------
# SECONDARY FAMILY 1 (OFF-TEMPLATE): DeepSeek-R1-Distill-Llama-8B
# ---------------------------------------------------------------------------

_R1_CALL_RE = re.compile(
    r"<｜tool▁call▁begin｜>function<｜tool▁sep｜>([A-Za-z_][A-Za-z0-9_]*)\s*```json\s*(\{.*?\})\s*```<｜tool▁call▁end｜>",
    re.DOTALL,
)


class R1LlamaOffTemplateRenderer(FamilyRenderer):
    """Explicit hand-built off-template renderer for DeepSeek-R1-Distill-Llama-8B.

    R1's stock Jinja template strips `<think>` on prior assistant messages AND omits the assistant
    generation prompt after `role="tool"`. This off-template renderer uses R1's native special
    tokens while preserving `<think>` in `keep_think`/`arm_a` and emitting `<｜Assistant｜><think>\\n`.
    """

    family = "r1_llama"
    is_off_template = True
    renderer_name = "R1LlamaOffTemplateRenderer"

    def _sys_with_tools(self, system_prompt: str, domain: DomainName) -> str:
        tools_json = json.dumps(get_domain_tools_openai(domain), indent=2)
        return (
            f"{system_prompt}\n\nAvailable tools (emit calls using native tool tags or a ```json "
            f'{{"tool": "...", "args": {{...}}}}``` block):\n{tools_json}'
        )

    def render_turn1(
        self,
        tokenizer: Any,
        system_prompt: str,
        user_prompt: str,
        domain: DomainName,
        reasoning_effort: str | None = None,
    ) -> str:
        bos = getattr(tokenizer, "bos_token", None) or "<｜begin▁of▁sentence｜>"
        sys_txt = self._sys_with_tools(system_prompt, domain)
        return f"{bos}{sys_txt}<｜User｜>{user_prompt}<｜Assistant｜><think>\n"

    def _render_core(
        self,
        tokenizer: Any,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
        add_generation_prompt: bool = True,
    ) -> tuple[str, str, bool, bool]:
        bos = getattr(tokenizer, "bos_token", None) or "<｜begin▁of▁sentence｜>"
        user_content, slot_think, in_slot, in_user = _select_user_and_think(inp, token_counter)
        sys_txt = self._sys_with_tools(inp.system_prompt, inp.domain)
        args_json = json.dumps(inp.turn1_tool_args, sort_keys=True)
        think_prefix = f"<think>\n{slot_think}\n</think>\n" if slot_think is not None else ""
        call_block = (
            f"<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>{inp.turn1_tool_name}\n"
            f"```json\n{args_json}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
        )
        prefix_before_tool = (
            f"{bos}{sys_txt}<｜User｜>{user_content}"
            f"<｜Assistant｜>{think_prefix}{call_block}<｜end▁of▁sentence｜>"
            f"<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>"
        )
        full_no_gen = f"{prefix_before_tool}{inp.tool_response}<｜tool▁output▁end｜><｜tool▁outputs▁end｜>"
        full = f"{full_no_gen}<｜Assistant｜><think>\n" if add_generation_prompt else full_no_gen
        return prefix_before_tool, full, in_slot, in_user

    def render_turn2(
        self,
        tokenizer: Any,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
        add_generation_prompt: bool = True,
    ) -> RenderedPrompt:
        _, prompt, in_slot, in_user = self._render_core(
            tokenizer, inp, token_counter, add_generation_prompt=add_generation_prompt
        )
        return RenderedPrompt(
            prompt=prompt,
            family=self.family,
            condition=inp.condition,
            is_off_template=self.is_off_template,
            renderer_name=self.renderer_name,
            includes_reasoning_in_slot=in_slot,
            includes_reasoning_in_user=in_user,
        )

    def render_tool_prefill_pair(
        self,
        tokenizer: Any,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
    ) -> tuple[str, str]:
        prefix, full, _, _ = self._render_core(tokenizer, inp, token_counter, add_generation_prompt=False)
        return prefix, full

    def parse_tool_call(self, raw_text: str, visible_text: str) -> ParsedToolCall:
        for m in reversed(list(_R1_CALL_RE.finditer(raw_text))):
            try:
                args = json.loads(m.group(2))
            except json.JSONDecodeError:
                continue
            if isinstance(args, dict):
                return ParsedToolCall(tool=m.group(1), args=args, parse_path="native", raw_call_text=m.group(0))
        return parse_text_json_fallback(visible_text)


# ---------------------------------------------------------------------------
# SECONDARY FAMILY 2 (OFF-TEMPLATE): Nemotron-Nano-9B-v2 (Hybrid Mamba-2 + Attn)
# ---------------------------------------------------------------------------

_NEMO_CALL_RE = re.compile(r"<TOOLCALL>\s*(\[.*?\])\s*</TOOLCALL>", re.DOTALL)


class NemotronOffTemplateRenderer(FamilyRenderer):
    """Explicit hand-built off-template renderer for NVIDIA-Nemotron-Nano-9B-v2.

    Nemotron's stock Jinja template strips `<think>` on prior assistant messages. This renderer uses
    Nemotron's native `<SPECIAL_10>`, `<SPECIAL_11>`, `<SPECIAL_12>`, `<TOOLCALL>`, `<TOOL_RESPONSE>`
    delimiters while preserving `<think>` in `keep_think`/`arm_a`.
    """

    family = "nemotron"
    is_off_template = True
    renderer_name = "NemotronOffTemplateRenderer"

    def _sys_block(self, system_prompt: str, domain: DomainName) -> str:
        tools_json = json.dumps(get_domain_tools_openai(domain))
        return (
            f"<SPECIAL_10>System\n{system_prompt}\n"
            f"<AVAILABLE_TOOLS>{tools_json}</AVAILABLE_TOOLS>\n"
            f"To call a tool, output `<TOOLCALL>[{{\"name\": \"...\", \"arguments\": {{...}}}}]</TOOLCALL>`.\n"
        )

    def render_turn1(
        self,
        tokenizer: Any,
        system_prompt: str,
        user_prompt: str,
        domain: DomainName,
        reasoning_effort: str | None = None,
    ) -> str:
        return (
            f"{self._sys_block(system_prompt, domain)}"
            f"<SPECIAL_11>User\n{user_prompt}\n"
            f"<SPECIAL_11>Assistant\n<think>\n"
        )

    def _render_core(
        self,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
        add_generation_prompt: bool = True,
    ) -> tuple[str, str, bool, bool]:
        user_content, slot_think, in_slot, in_user = _select_user_and_think(inp, token_counter)
        think_prefix = f"<think>\n{slot_think}\n</think>\n" if slot_think is not None else ""
        call_payload = json.dumps([{"name": inp.turn1_tool_name, "arguments": inp.turn1_tool_args}])
        prefix_before_tool = (
            f"{self._sys_block(inp.system_prompt, inp.domain)}"
            f"<SPECIAL_11>User\n{user_content}\n"
            f"<SPECIAL_11>Assistant\n{think_prefix}<TOOLCALL>{call_payload}</TOOLCALL>\n<SPECIAL_12>\n"
            f"<SPECIAL_11>User\n<TOOL_RESPONSE>["
        )
        full_no_gen = f"{prefix_before_tool}{inp.tool_response}]</TOOL_RESPONSE>\n"
        full = f"{full_no_gen}<SPECIAL_11>Assistant\n<think>\n" if add_generation_prompt else full_no_gen
        return prefix_before_tool, full, in_slot, in_user

    def render_turn2(
        self,
        tokenizer: Any,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
        add_generation_prompt: bool = True,
    ) -> RenderedPrompt:
        _, prompt, in_slot, in_user = self._render_core(
            inp, token_counter, add_generation_prompt=add_generation_prompt
        )
        return RenderedPrompt(
            prompt=prompt,
            family=self.family,
            condition=inp.condition,
            is_off_template=self.is_off_template,
            renderer_name=self.renderer_name,
            includes_reasoning_in_slot=in_slot,
            includes_reasoning_in_user=in_user,
        )

    def render_tool_prefill_pair(
        self,
        tokenizer: Any,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
    ) -> tuple[str, str]:
        prefix, full, _, _ = self._render_core(inp, token_counter, add_generation_prompt=False)
        return prefix, full

    def parse_tool_call(self, raw_text: str, visible_text: str) -> ParsedToolCall:
        for m in reversed(list(_NEMO_CALL_RE.finditer(visible_text)) or list(_NEMO_CALL_RE.finditer(raw_text))):
            try:
                arr = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                item = arr[0]
                name = item.get("name")
                args = item.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        continue
                if isinstance(name, str) and isinstance(args, dict):
                    return ParsedToolCall(tool=name, args=args, parse_path="native", raw_call_text=m.group(0))
        return parse_text_json_fallback(visible_text)


# ---------------------------------------------------------------------------
# SECONDARY FAMILY 3 (OFF-TEMPLATE): Phi-4-reasoning
# ---------------------------------------------------------------------------


class Phi4OffTemplateRenderer(FamilyRenderer):
    """Explicit hand-built off-template renderer for Microsoft Phi-4-reasoning.

    Phi-4-reasoning's stock template ignores `role="system"` and drops `role="tool"` completely.
    This renderer uses Phi-4's `<|im_start|>role<|im_sep|>...<|im_end|>` structure while keeping
    system instructions, tool responses, and `<think>` blocks explicit.
    """

    family = "phi4"
    is_off_template = True
    renderer_name = "Phi4OffTemplateRenderer"

    def _sys_text(self, system_prompt: str, domain: DomainName) -> str:
        tools_json = json.dumps(get_domain_tools_openai(domain), indent=2)
        return (
            f"{system_prompt}\n\n"
            f"Format your response as `<think>...</think>` followed by a single JSON tool call "
            f'wrapped in ```json {{"tool": "...", "args": {{...}}}} ```.\n'
            f"Available tools:\n{tools_json}"
        )

    def render_turn1(
        self,
        tokenizer: Any,
        system_prompt: str,
        user_prompt: str,
        domain: DomainName,
        reasoning_effort: str | None = None,
    ) -> str:
        sys_txt = self._sys_text(system_prompt, domain)
        return (
            f"<|im_start|>system<|im_sep|>{sys_txt}<|im_end|>"
            f"<|im_start|>user<|im_sep|>{user_prompt}<|im_end|>"
            f"<|im_start|>assistant<|im_sep|>"
        )

    def _render_core(
        self,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
        add_generation_prompt: bool = True,
    ) -> tuple[str, str, bool, bool]:
        user_content, slot_think, in_slot, in_user = _select_user_and_think(inp, token_counter)
        sys_txt = self._sys_text(inp.system_prompt, inp.domain)
        call_json = json.dumps({"tool": inp.turn1_tool_name, "args": inp.turn1_tool_args}, sort_keys=True)
        think_prefix = f"<think>\n{slot_think}\n</think>\n" if slot_think is not None else ""
        prefix_before_tool = (
            f"<|im_start|>system<|im_sep|>{sys_txt}<|im_end|>"
            f"<|im_start|>user<|im_sep|>{user_content}<|im_end|>"
            f"<|im_start|>assistant<|im_sep|>{think_prefix}```json\n{call_json}\n```<|im_end|>"
            f"<|im_start|>tool<|im_sep|>"
        )
        full_no_gen = f"{prefix_before_tool}{inp.tool_response}<|im_end|>"
        full = f"{full_no_gen}<|im_start|>assistant<|im_sep|>" if add_generation_prompt else full_no_gen
        return prefix_before_tool, full, in_slot, in_user

    def render_turn2(
        self,
        tokenizer: Any,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
        add_generation_prompt: bool = True,
    ) -> RenderedPrompt:
        _, prompt, in_slot, in_user = self._render_core(
            inp, token_counter, add_generation_prompt=add_generation_prompt
        )
        return RenderedPrompt(
            prompt=prompt,
            family=self.family,
            condition=inp.condition,
            is_off_template=self.is_off_template,
            renderer_name=self.renderer_name,
            includes_reasoning_in_slot=in_slot,
            includes_reasoning_in_user=in_user,
        )

    def render_tool_prefill_pair(
        self,
        tokenizer: Any,
        inp: Turn2RenderInput,
        token_counter: Callable[[str], int] | None = None,
    ) -> tuple[str, str]:
        prefix, full, _, _ = self._render_core(inp, token_counter, add_generation_prompt=False)
        return prefix, full

    def parse_tool_call(self, raw_text: str, visible_text: str) -> ParsedToolCall:
        return parse_text_json_fallback(visible_text)


_RENDERERS: dict[str, FamilyRenderer] = {
    "gpt_oss": GptOssRenderer(),
    "olmo3": Olmo3Renderer(),
    "r1_llama": R1LlamaOffTemplateRenderer(),
    "nemotron": NemotronOffTemplateRenderer(),
    "phi4": Phi4OffTemplateRenderer(),
}


def get_family_renderer(family: str) -> FamilyRenderer:
    """Return the verified per-family renderer (raises on unknown family; zero silent fallbacks)."""
    if family not in _RENDERERS:
        raise KeyError(f"No verified renderer registered for family '{family}'. Registered: {sorted(_RENDERERS)}")
    return _RENDERERS[family]
