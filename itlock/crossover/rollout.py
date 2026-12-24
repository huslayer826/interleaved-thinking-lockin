"""Closed-loop lockstep rollouts. Identical prompts are generated once and shared between cells."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from itlock.crossover.env import NOTE_SYSTEM, NOTED, REMINDER, REMOVED, RESULTS_RULE, SYSTEM_PROMPT, execute, note_request, score_submission, tool_schemas
from itlock.crossover.formats import Format, Step
from itlock.crossover.items import SIDES, Item, Side

# generate(prompts) -> [(text, finish_reason, n_tokens)]
Generate = Callable[[list[str]], list[tuple[str, str, int]]]


@dataclass(frozen=True)
class Policy:
    """What survives of the agent's reasoning from earlier turns."""

    name: str
    keep: str = "all"  # all | none | last
    remind: bool = False
    transplant: bool = False


POLICIES: dict[str, Policy] = {
    p.name: p
    for p in (
        Policy("keep"),
        Policy("strip", keep="none"),
        Policy("last1", keep="last"),
        Policy("keep_remind", remind=True),
        Policy("transplant", transplant=True),
    )
}


@dataclass
class Episode:
    item: Item
    prior: Side
    truth: Side
    policy: Policy
    results: str
    steps: list[Step] = field(default_factory=list)
    log: list[dict[str, Any]] = field(default_factory=list)
    status: str = "running"
    submission: dict[str, Any] | None = None

    @property
    def key(self) -> tuple[str, str, str, str, str]:
        return (self.item.item_id, self.prior, self.truth, self.policy.name, self.results)

    def view(self) -> list[Step]:
        """History as the model sees it under this policy."""
        n = len(self.steps)
        out = []
        for i, s in enumerate(self.steps):
            keep = self.policy.keep == "all" or (self.policy.keep == "last" and i == n - 1)
            result = s.result
            if self.results != "visible" and i < n - 1:
                # Errors and failed notes fall back to the plain placeholder.
                result = NOTED.format(note=s.note) if self.results == "notes" and s.note else REMOVED
            out.append(Step(s.think if keep else "", s.tool, s.args, result, s.kind))
        return out

    def system(self) -> str:
        """System prompt. The sentence about old results depends only on their fate, never on the policy."""
        return SYSTEM_PROMPT + RESULTS_RULE[self.results] + (REMINDER if self.policy.remind else "")


def make_episodes(items: Iterable[Item], policies: Iterable[str], results: Iterable[str]) -> list[Episode]:
    return [
        Episode(it, p, t, POLICIES[name], c)
        for it in items
        for name in policies
        for c in results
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
    notes: dict[str, tuple[str, int]] = {}
    for turn in range(max_steps):
        active = [e for e in episodes if e.status == "running"]
        if not active:
            return
        prompts = [
            fmt.render(tok, e.system(), e.item.user_prompt, tool_schemas(e.item), e.view(), effort)
            for e in active
        ]
        unique = list(dict.fromkeys(prompts))
        fresh: list[tuple[Step, str]] = []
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
            if e.results == "notes" and not res.done and res.kind != "error":
                fresh.append((e.steps[-1], fmt.render(tok, NOTE_SYSTEM, note_request(e.item, parsed.tool, parsed.args, res.text), [], [], effort)))
            if res.done:
                e.status = "submitted"
                e.submission = score_submission(e.item, e.prior, e.truth, parsed.args)
        todo = [p for p in dict.fromkeys(p for _, p in fresh) if p not in notes]
        if todo:
            notes.update({p: (fmt.answer(raw) if finish == "stop" else "", n) for p, (raw, finish, n) in zip(todo, generate(todo))})
        for step, p in fresh:
            step.note, step.note_tokens = notes[p]
        if on_turn:
            on_turn(turn, len(unique) + len(todo))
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
        donor = by.get((e.item.item_id, other, e.truth, "keep", e.results))
        if donor is None or not (ready_for_transplant(e) and ready_for_transplant(donor)):
            continue
        new = Episode(e.item, e.prior, e.truth, POLICIES["transplant"], e.results)
        new.steps = [Step(d.think, s.tool, s.args, s.result, s.kind, s.note, s.note_tokens) for s, d in zip(e.steps[:4], donor.steps[:4])]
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
        "results": e.results,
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
        "note_tokens": sum(s.note_tokens for s in e.steps),
        "prompt_chars": sum(x["prompt_chars"] for x in e.log),
        "steps": [{"think": s.think, "tool": s.tool, "args": s.args, "result": s.result, "kind": s.kind, "note": s.note} for s in e.steps],
        "log": e.log,
    }
