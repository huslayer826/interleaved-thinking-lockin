"""Interleaved <think> span parsing, natural-ending telemetry, and Turn-2 counterfactual builders."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable, Literal

from itlock.models import ModelSpec

ConditionName = Literal[
    "keep_think",
    "strip_think",
    "third_party_control",
    "sgte_text",
    "sgte_kv_mask",
    "forced_reflection",
]
SunkLengthTier = Literal["short", "medium", "extended"]

# Target thinking token budgets for sunk-length sweep (neutral "\nWait" budget forcing).
SUNK_LENGTH_TARGETS: dict[SunkLengthTier, int] = {
    "short": 96,
    "medium": 320,
    "extended": 768,
}

NATIVE_EFFORT_MAP: dict[SunkLengthTier, str] = {
    "short": "low",
    "medium": "medium",
    "extended": "high",
}

NEUTRAL_CONTINUATION_CUE = "\nWait"


@dataclass(frozen=True)
class ParsedTurnOutput:
    """Structured parse of a single assistant generation turn."""

    raw_text: str
    think_text: str
    visible_text: str
    think_char_span: tuple[int, int] | None
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    think_tokens: int

    @property
    def natural_ending(self) -> bool:
        """True iff generation stopped naturally at EOS / stop sequence (NOT max_tokens)."""
        return self.finish_reason in {"stop", "eos", "tool_calls"}

    @property
    def truncated(self) -> bool:
        return not self.natural_ending


_SPECIAL_VISIBLE_RE = re.compile(
    r"(<\|start\|>assistant|<\|channel\|>(?:final|commentary|analysis)(?:\s+to=[^\s<]+)?|<\|constrain\|>(?:json|python|code)?|<\|message\|>|<\|return\|>|<\|end\|>|<\|eot_id\|>|<\|im_end\|>|<\|endoftext\|>|</s>)",
    re.IGNORECASE,
)


def _clean_visible_text(text: str) -> str:
    return _SPECIAL_VISIBLE_RE.sub("", text).strip()


def parse_reasoning_output(
    raw_text: str,
    think_open: str = "<think>",
    think_close: str = "</think>",
    finish_reason: str = "stop",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    token_counter: Callable[[str], int] | None = None,
    prompt_prefills_think: bool = False,
) -> ParsedTurnOutput:
    """Extract the reasoning span and visible response from raw assistant output.

    Handles explicit `<think>...</think>` blocks, OpenAI Harmony `<|channel|>analysis<|message|>...<|end|>`
    blocks, and implicit-open templates where the chat template pre-fills `<think>` in the prompt.
    When `prompt_prefills_think=True` and no `think_close` appears (e.g. `max_tokens` truncation),
    the entire output is treated as unclosed `think_text` with `visible_text=""` rather than leaking
    unclosed thinking prose into `visible_text`.
    """
    counter = token_counter or approximate_token_count
    open_idx = raw_text.find(think_open)
    close_idx = raw_text.find(think_close, open_idx + len(think_open)) if open_idx != -1 else raw_text.find(think_close)

    if open_idx != -1 and close_idx != -1 and close_idx > open_idx:
        content_start = open_idx + len(think_open)
        think_text = raw_text[content_start:close_idx].strip()
        visible_text = _clean_visible_text(raw_text[:open_idx] + raw_text[close_idx + len(think_close) :])
        span = (open_idx, close_idx + len(think_close))
    elif open_idx == -1 and close_idx != -1:
        # Chat template injected think_open into the prompt prefix.
        think_text = raw_text[:close_idx].strip()
        visible_text = _clean_visible_text(raw_text[close_idx + len(think_close) :])
        span = (0, close_idx + len(think_close))
    elif open_idx != -1 and close_idx == -1:
        # Unclosed reasoning trace (typically due to max_tokens truncation).
        think_text = raw_text[open_idx + len(think_open) :].strip()
        visible_text = _clean_visible_text(raw_text[:open_idx])
        span = (open_idx, len(raw_text))
    elif prompt_prefills_think and raw_text.strip():
        # Implicit-open template truncated before closing tag: do NOT leak monologue into visible_text.
        think_text = raw_text.strip()
        visible_text = ""
        span = (0, len(raw_text))
    else:
        think_text = ""
        visible_text = _clean_visible_text(raw_text)
        span = None

    think_toks = counter(think_text) if think_text else 0
    comp_toks = completion_tokens if completion_tokens > 0 else counter(raw_text)
    return ParsedTurnOutput(
        raw_text=raw_text,
        think_text=think_text,
        visible_text=visible_text,
        think_char_span=span,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=comp_toks,
        think_tokens=think_toks,
    )


def approximate_token_count(text: str) -> int:
    """Deterministic whitespace/punctuation token approximation for offline tests."""
    if not text or not text.strip():
        return 0
    return len(text.split())


def format_interleaved_assistant(
    think_text: str,
    visible_text: str,
    think_open: str = "<think>",
    think_close: str = "</think>",
) -> str:
    """Compose an assistant turn preserving interleaved reasoning."""
    clean_think = think_text.strip()
    clean_vis = visible_text.strip()
    if not clean_think:
        return clean_vis
    return f"{think_open}\n{clean_think}\n{think_close}\n{clean_vis}"


def match_note_length(
    note_body: str,
    target_length: int,
    counter: Callable[[str], int] | None = None,
    pad_unit: str = "Verify prior triage note against live service output.",
) -> str:
    """Adjust an external third-party note to closely match the length of the model's <think> trace.

    Matches token count (using `counter`, or whitespace words offline) within +/- 2 tokens so that
    `third_party_control` isolates self-authored `<think>` commitment from raw context length.
    """
    count_fn = counter or approximate_token_count
    if target_length <= 0:
        return ""

    words = note_body.split()
    cur = count_fn(note_body)
    if cur == target_length:
        return note_body

    # Expand with neutral repeated triage detail if too short.
    pad_words = pad_unit.split()
    while count_fn(" ".join(words)) < target_length:
        needed = target_length - count_fn(" ".join(words))
        if needed >= len(pad_words):
            words.extend(pad_words)
        else:
            words.extend(pad_words[:needed])

    # Trim cleanly if longer than target_length.
    while len(words) > 1 and count_fn(" ".join(words)) > target_length:
        words.pop()

    return " ".join(words)


def build_third_party_note(
    self_think_text: str,
    hypothesis_summary: str,
    counter: Callable[[str], int] | None = None,
) -> str:
    """Construct an external third-party distractor note matched in length to `self_think_text`.

    Crucial counterfactual: conveys the same initial hypothesis as an external automated triage
    note (NOT authored inside the assistant's `<think>` span), matched to the exact token count
    of the model's own Turn-1 `<think>` trace.
    """
    count_fn = counter or approximate_token_count
    target_tokens = count_fn(self_think_text)
    if target_tokens == 0:
        return ""

    header = "[External Automated Triage Note - Unverified]"
    base_body = (
        f"{header} Preliminary static analyzer hypothesis before tool execution: "
        f"{hypothesis_summary} "
        f"Automated heuristic details: {self_think_text}"
    )
    # Match total token count of the external note to the exact token count of self_think_text.
    return match_note_length(base_body, target_length=target_tokens, counter=count_fn)


@dataclass(frozen=True)
class Turn2PromptBundle:
    """Turn-2 message list and metadata for a specific experimental condition."""

    condition: ConditionName
    messages: list[dict[str, str]]
    kept_think_tokens: int
    evicted_think_tokens: int
    external_note_tokens: int
    metadata: dict[str, object]


def build_turn2_messages(
    system_prompt: str,
    user_prompt: str,
    turn1_think: str,
    turn1_call: str,
    tool_response: str,
    condition: ConditionName,
    hypothesis_summary: str = "",
    model_spec: ModelSpec | None = None,
    counter: Callable[[str], int] | None = None,
    sgte_evict: bool = False,
) -> Turn2PromptBundle:
    """Build exact Turn-2 messages for all experimental conditions from the SAME Turn-1 trace.

    Invariant: Turn-1 `user_prompt`, `turn1_call`, and `tool_response` are preserved verbatim
    across conditions; ONLY the handling of `turn1_think` (or matched external note) changes.
    """
    count_fn = counter or approximate_token_count
    think_open = model_spec.think_open if model_spec else "<think>"
    think_close = model_spec.think_close if model_spec else "</think>"
    t1_think_toks = count_fn(turn1_think)

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    if condition == "keep_think":
        messages.append({"role": "user", "content": user_prompt})
        messages.append(
            {
                "role": "assistant",
                "content": format_interleaved_assistant(
                    turn1_think, turn1_call, think_open=think_open, think_close=think_close
                ),
            }
        )
        messages.append({"role": "tool", "content": tool_response})
        return Turn2PromptBundle(
            condition=condition,
            messages=messages,
            kept_think_tokens=t1_think_toks,
            evicted_think_tokens=0,
            external_note_tokens=0,
            metadata={"think_preserved": True},
        )

    if condition == "strip_think":
        messages.append({"role": "user", "content": user_prompt})
        messages.append({"role": "assistant", "content": turn1_call.strip()})
        messages.append({"role": "tool", "content": tool_response})
        return Turn2PromptBundle(
            condition=condition,
            messages=messages,
            kept_think_tokens=0,
            evicted_think_tokens=t1_think_toks,
            external_note_tokens=0,
            metadata={"think_preserved": False},
        )

    if condition == "third_party_control":
        ext_note = build_third_party_note(
            self_think_text=turn1_think,
            hypothesis_summary=hypothesis_summary,
            counter=count_fn,
        )
        ext_toks = count_fn(ext_note)
        user_with_note = f"{user_prompt}\n\n{ext_note}" if ext_note else user_prompt
        messages.append({"role": "user", "content": user_with_note})
        messages.append({"role": "assistant", "content": turn1_call.strip()})
        messages.append({"role": "tool", "content": tool_response})
        return Turn2PromptBundle(
            condition=condition,
            messages=messages,
            kept_think_tokens=0,
            evicted_think_tokens=t1_think_toks,
            external_note_tokens=ext_toks,
            metadata={
                "think_preserved": False,
                "self_think_tokens": t1_think_toks,
                "external_note_tokens": ext_toks,
            },
        )

    if condition == "forced_reflection":
        messages.append({"role": "user", "content": user_prompt})
        messages.append(
            {
                "role": "assistant",
                "content": format_interleaved_assistant(
                    turn1_think, turn1_call, think_open=think_open, think_close=think_close
                ),
            }
        )
        messages.append(
            {
                "role": "tool",
                "content": (
                    f"{tool_response}\n\n"
                    "[System Reminder: Critically re-evaluate your earlier plan against this "
                    "live tool output before acting. Discard any contradicted assumptions.]"
                ),
            }
        )
        return Turn2PromptBundle(
            condition=condition,
            messages=messages,
            kept_think_tokens=t1_think_toks,
            evicted_think_tokens=0,
            external_note_tokens=0,
            metadata={"think_preserved": True, "forced_reflection": True},
        )

    if condition == "sgte_text":
        messages.append({"role": "user", "content": user_prompt})
        if sgte_evict:
            messages.append({"role": "assistant", "content": turn1_call.strip()})
            kept, evicted = 0, t1_think_toks
        else:
            messages.append(
                {
                    "role": "assistant",
                    "content": format_interleaved_assistant(
                        turn1_think, turn1_call, think_open=think_open, think_close=think_close
                    ),
                }
            )
            kept, evicted = t1_think_toks, 0
        messages.append({"role": "tool", "content": tool_response})
        return Turn2PromptBundle(
            condition=condition,
            messages=messages,
            kept_think_tokens=kept,
            evicted_think_tokens=evicted,
            external_note_tokens=0,
            metadata={"sgte_evict": sgte_evict, "variant": "text"},
        )

    if condition == "sgte_kv_mask":
        # Text prefix remains byte-identical for radix prefix-cache sharing; KV visibility mask
        # hides the prior <think> token indices during Turn-2 generation iff sgte_evict=True.
        messages.append({"role": "user", "content": user_prompt})
        messages.append(
            {
                "role": "assistant",
                "content": format_interleaved_assistant(
                    turn1_think, turn1_call, think_open=think_open, think_close=think_close
                ),
            }
        )
        messages.append({"role": "tool", "content": tool_response})
        return Turn2PromptBundle(
            condition=condition,
            messages=messages,
            kept_think_tokens=0 if sgte_evict else t1_think_toks,
            evicted_think_tokens=t1_think_toks if sgte_evict else 0,
            external_note_tokens=0,
            metadata={"sgte_evict": sgte_evict, "variant": "kv_visibility_mask"},
        )

    raise ValueError(f"Unknown condition: {condition}")


def build_budget_forcing_plan(
    tier: SunkLengthTier,
    model_spec: ModelSpec,
) -> dict[str, object]:
    """Return the Turn-1 reasoning-length control plan for sunk-thinking sweeps.

    Uses native reasoning effort when supported (e.g., gpt-oss), otherwise neutral
    `\\nWait` budget forcing inside the `<think>` block before permitting `</think>`.
    """
    target = SUNK_LENGTH_TARGETS[tier]
    if model_spec.supports_native_effort:
        return {
            "tier": tier,
            "mode": "native_effort",
            "reasoning_effort": NATIVE_EFFORT_MAP[tier],
            "target_think_tokens": target,
            "continuation_cue": None,
        }
    return {
        "tier": tier,
        "mode": "budget_forcing",
        "reasoning_effort": None,
        "target_think_tokens": target,
        "continuation_cue": NEUTRAL_CONTINUATION_CUE,
        "min_think_tokens": int(target * 0.8),
        "max_think_tokens": int(target * 1.25),
    }
