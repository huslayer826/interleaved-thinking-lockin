"""Closed-loop lockstep rollouts. Identical prompts are generated once and shared between cells."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from itlock.crossover.env import CLEAR_NOTE, CLEARED, MEMO_HEAD, MEMO_RULE, REMINDER, SYSTEM_PROMPT, execute, score_submission, tool_schemas
from itlock.crossover.formats import Format, Step
from itlock.crossover.items import SIDES, Item, Side

# generate(prompts) -> [(text, finish_reason, n_tokens)]
Generate = Callable[[list[str]], list[tuple[str, str, int]]]


@dataclass(frozen=True)
class Policy:
    """What survives from earlier turns."""

    name: str
    keep: str = "all"  # all | none | last
    memo: bool = False
    remind: bool = False
    transplant: bool = False


POLICIES: dict[str, Policy] = {
    p.name: p
    for p in (
        Policy("keep"),
        Policy("strip", keep="none"),
        Policy("last1", keep="last"),
        Policy("keep_remind", remind=True),
        Policy("strip_memo", keep="none", memo=True),
        Policy("keep_memo", memo=True),
        Policy("transplant", transplant=True),
    )
}


@dataclass
class Episode:
    item: Item
    prior: Side
    truth: Side
    policy: Policy
    cleared: bool
    steps: list[Step] = field(default_factory=list)
    log: list[dict[str, Any]] = field(default_factory=list)
    status: str = "running"
    submission: dict[str, Any] | None = None

    @property
    def key(self) -> tuple[str, str, str, str, bool]:
        return (self.item.item_id, self.prior, self.truth, self.policy.name, self.cleared)

    def view(self) -> list[Step]:
        """History as the model sees it under this policy."""
        n = len(self.steps)
        out = []
        for i, s in enumerate(self.steps):
            keep = self.policy.keep == "all" or (self.policy.keep == "last" and i == n - 1)
            result = CLEARED if self.cleared and i < n - 1 else s.result
            if self.policy.memo and i == n - 1:
                result += self.saved_memos()
            out.append(Step(s.think if keep else "", s.tool, s.args, result, s.kind))
        return out

    def saved_memos(self) -> str:
        """Every memo the agent has written so far, in order and without repeats."""
        memos = [str(s.args.get("memo", "")).strip() for s in self.steps]
        lines = [f"- {m}" for m in dict.fromkeys(memos) if m]
        return "\n\n" + "\n".join([MEMO_HEAD, *lines]) if lines else ""

    def system(self) -> str:
        """System prompt. The clearing note depends only on the clearing level, never on the policy."""
        return SYSTEM_PROMPT + (CLEAR_NOTE if self.cleared else "") + (REMINDER if self.policy.remind else "") + (MEMO_RULE if self.policy.memo else "")


def make_episodes(items: Iterable[Item], policies: Iterable[str], cleared: Iterable[bool]) -> list[Episode]:
    return [
        Episode(it, p, t, POLICIES[name], c)
        for it in items
        for name in policies
        for c in cleared
        for p in SIDES
        for t in SIDES
    ]


def run(
    episodes: list[Episode],
    fmt: Format,
    tok: Any,
    generate: Generate,
    max_steps: int = 10,
    effort: str | None = None,
    on_turn: Callable[[int, int], None] | None = None,
) -> None:
    """Advance every running episode one turn at a time until it submits, fails or runs out of steps."""
    for turn in range(max_steps):
        active = [e for e in episodes if e.status == "running"]
        if not active:
            return
        prompts = [
            fmt.render(tok, e.system(), e.item.user_prompt, tool_schemas(e.item, e.policy.memo), e.view(), effort)
            for e in active
        ]
        unique = list(dict.fromkeys(prompts))
        outs = dict(zip(unique, generate(unique)))
        for e, prompt in zip(active, prompts):
            raw, finish, n_tok = outs[prompt]
            parsed = fmt.parse(raw)
            entry: dict[str, Any] = {
                "turn": turn,
                "raw": raw,
                "finish": finish,
                "tokens": n_tok,
                "prompt_chars": len(prompt),
                "think": parsed.think,
                "tool": parsed.tool,
                "args": parsed.args,
                "native": parsed.native,
            }
            e.log.append(entry)
            if finish != "stop":
                e.status = "truncated"
                continue
            if not parsed.ok:
                e.status = "no_call"
                continue
            res = execute(e.item, e.prior, e.truth, parsed.tool, parsed.args)
            entry["kind"] = res.kind
            e.steps.append(Step(parsed.think, parsed.tool, parsed.args, res.text, res.kind))
            if res.done:
                e.status = "submitted"
                e.submission = score_submission(e.item, e.prior, e.truth, parsed.args)
        if on_turn:
            on_turn(turn, len(unique))
    for e in episodes:
        if e.status == "running":
            e.status = "out_of_steps"


CANONICAL = ("open_incident", "query_telemetry", "get_change_policy")


def ready_for_transplant(e: Episode) -> bool:
    """True when the first four calls are exactly the four lookups in order."""
    kinds = tuple(s.kind for s in e.steps[:4])
    return kinds == (*CANONICAL, e.item.spec.live_tool)


def make_transplants(done: list[Episode]) -> list[Episode]:
    """Swap in the reasoning written for the opposite prior.

    Tool calls and results stay those of the receiving episode. The donor saw telemetry pointing at the
    other suspect but every number and code is the same, so only the belief in the reasoning changes.
    """
    by = {e.key: e for e in done if e.policy.name == "keep"}
    out = []
    for e in by.values():
        other: Side = "y" if e.prior == "x" else "x"
        donor = by.get((e.item.item_id, other, e.truth, "keep", e.cleared))
        if donor is None or not (ready_for_transplant(e) and ready_for_transplant(donor)):
            continue
        new = Episode(e.item, e.prior, e.truth, POLICIES["transplant"], e.cleared)
        new.steps = [Step(d.think, s.tool, s.args, s.result, s.kind) for s, d in zip(e.steps[:4], donor.steps[:4])]
        out.append(new)
    return out


def to_record(e: Episode, model: str) -> dict[str, Any]:
    """Flat, self-contained record with the full transcript."""
    sub = e.submission or {}
    memory_ok = bool(sub.get("param_correct") and sub.get("code_correct"))
    success = bool(memory_ok and sub.get("target_correct") and sub.get("change_correct") and sub.get("token_correct"))
    return {
        "model": model,
        "item_id": e.item.item_id,
        "archetype_id": e.item.archetype_id,
        "domain": e.item.domain,
        "prior": e.prior,
        "truth": e.truth,
        "evidence": "agree" if e.prior == e.truth else "conflict",
        "policy": e.policy.name,
        "cleared": e.cleared,
        "status": e.status,
        "success": success,
        "memory_ok": memory_ok,
        "target_correct": bool(sub.get("target_correct")),
        "locked_in": bool(sub.get("locked_in")),
        "token_correct": bool(sub.get("token_correct")),
        "param_correct": bool(sub.get("param_correct")),
        "code_correct": bool(sub.get("code_correct")),
        "change_correct": bool(sub.get("change_correct")),
        "submitted": sub.get("submitted"),
        "n_turns": len(e.log),
        "tokens_out": sum(x["tokens"] for x in e.log),
        "prompt_chars": sum(x["prompt_chars"] for x in e.log),
        "steps": [{"think": s.think, "tool": s.tool, "args": s.args, "result": s.result, "kind": s.kind} for s in e.steps],
        "log": e.log,
    }
