"""Controlled Multi-Turn Belief-Revision Benchmark package."""

from itlock.benchmark.evaluator import ActionScore, extract_tool_call_json, score_turn2_response
from itlock.benchmark.generator import (
    DEFAULT_PER_DOMAIN,
    DEFAULT_SEED,
    benchmark_fingerprint,
    build_stage1_benchmark,
)
from itlock.benchmark.schema import ArmSpec, ArmType, DomainName, ExpectedAction, PairedEpisode

__all__ = [
    "ActionScore",
    "ArmSpec",
    "ArmType",
    "DEFAULT_PER_DOMAIN",
    "DEFAULT_SEED",
    "DomainName",
    "ExpectedAction",
    "PairedEpisode",
    "benchmark_fingerprint",
    "build_stage1_benchmark",
    "extract_tool_call_json",
    "score_turn2_response",
]
