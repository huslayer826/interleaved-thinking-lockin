"""Deterministic generator for the 256-pair Controlled Multi-Turn Belief-Revision Benchmark."""

from __future__ import annotations

import hashlib
import json
from typing import Iterable

from itlock.benchmark.domains import (
    generate_api_state_episodes,
    generate_code_debug_episodes,
    generate_config_drift_episodes,
    generate_sql_schema_episodes,
)
from itlock.benchmark.schema import DomainName, PairedEpisode

DEFAULT_SEED = 202701
DEFAULT_PER_DOMAIN = 64

_DOMAIN_GENERATORS = {
    "code_debug": generate_code_debug_episodes,
    "sql_schema": generate_sql_schema_episodes,
    "api_state": generate_api_state_episodes,
    "config_drift": generate_config_drift_episodes,
}


def build_stage1_benchmark(
    per_domain: int = DEFAULT_PER_DOMAIN,
    seed: int = DEFAULT_SEED,
    domains: Iterable[DomainName] | None = None,
) -> list[PairedEpisode]:
    """Build the full paired benchmark (default: 64 x 4 = 256 paired episodes)."""
    selected = list(domains) if domains is not None else list(_DOMAIN_GENERATORS.keys())
    episodes: list[PairedEpisode] = []
    for dom in selected:
        if dom not in _DOMAIN_GENERATORS:
            raise ValueError(f"Unknown domain '{dom}'. Expected one of {sorted(_DOMAIN_GENERATORS)}")
        episodes.extend(_DOMAIN_GENERATORS[dom](count=per_domain, seed=seed))
    return episodes


def benchmark_fingerprint(episodes: list[PairedEpisode]) -> str:
    """Compute a deterministic SHA-256 hash over episode IDs, Turn-1 calls, and arm responses."""
    h = hashlib.sha256()
    for ep in episodes:
        payload = {
            "id": ep.episode_id,
            "domain": ep.domain,
            "t1_call": ep.turn1_call_json,
            "confirm_obs": ep.confirming_arm.tool_response,
            "refute_obs": ep.refuting_arm.tool_response,
        }
        h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return h.hexdigest()
