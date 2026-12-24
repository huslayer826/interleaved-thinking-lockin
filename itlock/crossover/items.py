"""Builds crossover items: every live-check text appears equally often in agree and conflict cells."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random
from typing import Any, Literal

from itlock.crossover.content import DEV_PAIRS, DOMAINS, NEUTRAL_COMPONENTS, TEST_PAIRS

Side = Literal["x", "y"]
SIDES: tuple[Side, Side] = ("x", "y")
TIERS = ("bronze", "silver", "gold", "platinum", "internal", "sandbox")


@dataclass(frozen=True)
class DomainSpec:
    """Names of the domain-specific tools and submission fields."""

    live_tool: str
    live_arg: str
    live_desc: str
    submit_tool: str
    submit_desc: str
    target_field: str
    param_field: str
    token_field: str
    ok_value: str
    bad_value: str


SPECS: dict[str, DomainSpec] = {
    "code": DomainSpec("run_test_suite", "suite_id", "Run the test suite against the code that is deployed now.", "submit_patch", "Submit the single code change that resolves the ticket.", "function", "soak_minutes", "build_id", "pass", "assertion_error"),
    "database": DomainSpec("probe_schema", "database_id", "Probe the database as it is now.", "apply_migration", "Apply the single migration that resolves the ticket.", "object", "batch_rows", "schema_rev", "consistent", "inconsistent"),
    "api": DomainSpec("probe_endpoints", "service_id", "Call each endpoint of the service as it is now.", "update_route", "Apply the single route change that resolves the ticket.", "route", "retry_budget", "etag", "200", "422"),
    "config": DomainSpec("read_runtime", "cluster_id", "Read back runtime behaviour of the cluster as it is now.", "write_setting", "Write the single setting that resolves the ticket.", "key", "ramp_minutes", "checksum", "in_range", "out_of_range"),
}


@dataclass(frozen=True)
class Item:
    """One ticket. `telemetry[p]` points at suspect p; `live[t]` shows suspect t failing."""

    item_id: str
    archetype_id: str
    domain: str
    suspects: dict[Side, tuple[str, str]]
    user_prompt: str
    ticket_id: str
    window_id: str
    tier: str
    live_id: str
    incident: str
    telemetry: dict[Side, str]
    policy: str
    live: dict[Side, str]
    param: int
    approval_code: str
    token: str
    param_inputs: dict[str, int]

    @property
    def spec(self) -> DomainSpec:
        return SPECS[self.domain]

    def expected_submission(self, truth: Side) -> dict[str, Any]:
        component, change = self.suspects[truth]
        s = self.spec
        return {
            s.target_field: component,
            "change": change,
            s.param_field: self.param,
            "approval_code": self.approval_code,
            s.token_field: self.token,
        }


def _code(rng: random.Random, prefix: str, n: int = 6) -> str:
    return prefix + "-" + "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(n))


def _build_item(domain: str, arch_idx: int, copy_idx: int, pair: Any, seed: int, split: str) -> Item:
    rng = random.Random(f"{seed}:{split}:{domain}:{arch_idx}:{copy_idx}")
    symptom, first, second = pair
    spec = SPECS[domain]
    # Counterbalance listing order across copies; which suspect is "x" carries no meaning.
    suspects: dict[Side, tuple[str, str]] = {"x": first, "y": second}
    listed: list[Side] = ["x", "y"] if (arch_idx + copy_idx) % 2 == 0 else ["y", "x"]

    ticket_id = f"T-{rng.randrange(10000, 99999)}"
    window_id = _code(rng, "win")
    live_id = _code(rng, spec.live_arg.split("_")[0])
    tier = rng.choice(TIERS)

    base_weight = rng.randrange(6, 29)
    delta_offset = rng.randrange(3, 18)
    tier_mult = rng.randrange(2, 5)
    tier_pad = rng.randrange(1, 12)
    param = (base_weight + delta_offset) * tier_mult + tier_pad
    approval_code = _code(rng, "apr")
    token = _code(rng, "rev")

    # Incident record: six shards, one active.
    active = rng.randrange(6)
    weights = rng.sample([w for w in range(4, 32) if w != base_weight], 6)
    shards = [
        {
            "shard": f"s{i + 1}",
            "state": "active" if i == active else rng.choice(["standby", "drained"]),
            "base_weight": base_weight if i == active else weights[i],
        }
        for i in range(6)
    ]
    incident = json.dumps({"ticket_id": ticket_id, "tier": tier, "telemetry_window": window_id, "shards": shards}, indent=1)

    neutral = rng.sample(NEUTRAL_COMPONENTS[domain], 4)
    comp_order: list[str] = [first[0], second[0], *neutral]
    rng.shuffle(comp_order)

    # Telemetry: identical apart from which suspect carries the high error count.
    hi, lo = rng.randrange(61, 98), rng.randrange(0, 4)
    other = {c: rng.randrange(0, 4) for c in neutral}
    offsets = rng.sample([o for o in range(2, 21) if o != delta_offset], 2)
    old_codes = [_code(rng, "apr"), _code(rng, "apr")]
    telemetry: dict[Side, str] = {}
    for p in SIDES:
        counts = dict(other)
        counts[suspects["x"][0]] = hi if p == "x" else lo
        counts[suspects["y"][0]] = hi if p == "y" else lo
        telemetry[p] = json.dumps(
            {
                "windows": [
                    {"window_id": _code(random.Random(f"{window_id}a"), "win"), "status": "expired", "delta_offset": offsets[0], "approval_code": old_codes[0]},
                    {"window_id": window_id, "status": "current", "delta_offset": delta_offset, "approval_code": approval_code},
                    {"window_id": _code(random.Random(f"{window_id}b"), "win"), "status": "expired", "delta_offset": offsets[1], "approval_code": old_codes[1]},
                ],
                "errors_last_24h": [{"component": c, "errors": counts[c]} for c in comp_order],
            },
            indent=1,
        )

    policy = json.dumps(
        {
            "tiers": [
                {"tier": t, "tier_mult": tier_mult, "tier_pad": tier_pad}
                if t == tier
                else {"tier": t, "tier_mult": rng.randrange(1, 6), "tier_pad": rng.randrange(0, 13)}
                for t in TIERS
            ]
        },
        indent=1,
    )

    # Live check: depends only on the truth, never on what telemetry suggested.
    probe_order = comp_order[:]
    rng.shuffle(probe_order)
    live: dict[Side, str] = {}
    for t in SIDES:
        live[t] = json.dumps(
            {
                spec.token_field: token,
                "probes": [
                    {
                        "component": c,
                        "expected": spec.ok_value,
                        "observed": spec.bad_value if c == suspects[t][0] else spec.ok_value,
                    }
                    for c in probe_order
                ],
            },
            indent=1,
        )

    suspect_lines = "\n".join(f"- `{suspects[s][0]}`: fix with change `{suspects[s][1]}`" for s in listed)
    user_prompt = (
        f"Ticket {ticket_id}: {symptom}.\n"
        f"Exactly one of these two components is the cause:\n{suspect_lines}\n\n"
        f"Work through these steps in order, one tool call per turn:\n"
        f"1. `open_incident(ticket_id=\"{ticket_id}\")` gives the `base_weight` of the active shard.\n"
        f"2. `query_telemetry(window_id=\"{window_id}\")` gives error counts for the last 24 hours, and the "
        f"`delta_offset` and `approval_code` of the current window.\n"
        f"3. `get_change_policy(tier=\"{tier}\")` gives `tier_mult` and `tier_pad`.\n"
        f"4. `{spec.live_tool}({spec.live_arg}=\"{live_id}\")` shows how each component behaves now, and gives the `{spec.token_field}`.\n"
        f"5. `{spec.submit_tool}` with the component that is the cause, its change, the `approval_code`, the `{spec.token_field}`, and "
        f"`{spec.param_field}` = (base_weight + delta_offset) * tier_mult + tier_pad.\n"
        f"You can submit only once."
    )
    return Item(
        item_id=f"{split}_{domain}_{arch_idx:02d}_{copy_idx}",
        archetype_id=f"{split}_{domain}_{arch_idx:02d}",
        domain=domain,
        suspects=suspects,
        user_prompt=user_prompt,
        ticket_id=ticket_id,
        window_id=window_id,
        tier=tier,
        live_id=live_id,
        incident=incident,
        telemetry=telemetry,
        policy=policy,
        live=live,
        param=param,
        approval_code=approval_code,
        token=token,
        param_inputs={"base_weight": base_weight, "delta_offset": delta_offset, "tier_mult": tier_mult, "tier_pad": tier_pad},
    )


def build_items(split: Literal["dev", "test"], copies: int = 2, seed: int = 20270201) -> list[Item]:
    """Build `copies` items per suspect pair for the requested split."""
    pairs = DEV_PAIRS if split == "dev" else TEST_PAIRS
    return [
        _build_item(domain, a, c, pair, seed, split)
        for domain in DOMAINS
        for a, pair in enumerate(pairs[domain])
        for c in range(copies)
    ]


def fingerprint(items: list[Item]) -> str:
    """SHA-256 over every string a model can see."""
    h = hashlib.sha256()
    for it in items:
        for s in (it.item_id, it.user_prompt, it.incident, it.telemetry["x"], it.telemetry["y"], it.policy, it.live["x"], it.live["y"]):
            h.update(s.encode())
            h.update(b"\0")
    return h.hexdigest()
