"""E6/E7: Multi-turn Radix Prefix-Cache, KV HBM Footprint, and End-to-End Latency Pareto Simulator.

Models block-paged radix prefix-cache hit rates (vLLM PagedAttention / SGLang / PORTAL),
peak KV-cache + hybrid Mamba-2 SSM state HBM footprint, recomputed prefill tokens, extra
auxiliary LLM calls (e.g., isolated note-taking / summarization / AC3), and roofline latency
directly across real multi-turn episode trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from itlock.models import validate_model_allowed

ServingMode = Literal[
    "keep_all",
    "strip_all_text",
    "keep_last_text",
    "keep_remind",
    "isolated_notes_strip",
    "llm_summary",
    "radix_visibility_mask_on_refute",
]


@dataclass(frozen=True)
class ArchMemoryProfile:
    """Exact KV-cache bytes/token and constant SSM state bytes/sequence for allowlisted models."""

    model_key: str
    kv_bytes_per_token: int
    ssm_state_bytes_per_seq: int
    supports_prefix_cache: bool
    prefill_tok_per_s: float  # A100-40GB / A40 reference throughput
    decode_tok_per_s: float


ARCH_MEMORY_PROFILES: dict[str, ArchMemoryProfile] = {
    "gpt-oss-20b": ArchMemoryProfile("gpt-oss-20b", 24 * 2 * 8 * 64 * 2, 0, True, 8500.0, 140.0),
    "nemotron-nano-9b-v2": ArchMemoryProfile("nemotron-nano-9b-v2", 4 * 2 * 8 * 128 * 2, 26 * 128 * 80 * 128 * 4, False, 6500.0, 95.0),
    "olmo-3-7b-think": ArchMemoryProfile("olmo-3-7b-think", 32 * 2 * 8 * 128 * 2, 0, True, 9000.0, 120.0),
    "olmo-3-32b-think": ArchMemoryProfile("olmo-3-32b-think", 64 * 2 * 8 * 128 * 2, 0, True, 4200.0, 52.0),
    "r1-distill-llama-8b": ArchMemoryProfile("r1-distill-llama-8b", 32 * 2 * 8 * 128 * 2, 0, True, 9000.0, 120.0),
    "r1-distill-llama-70b": ArchMemoryProfile("r1-distill-llama-70b", 80 * 2 * 8 * 128 * 2, 0, True, 2400.0, 32.0),
    "nemotron-super-49b": ArchMemoryProfile("nemotron-super-49b", 64 * 2 * 8 * 128 * 2, 0, True, 3200.0, 40.0),
    "phi-4-reasoning": ArchMemoryProfile("phi-4-reasoning", 40 * 2 * 10 * 128 * 2, 0, True, 6000.0, 75.0),
    "gpt-oss-120b": ArchMemoryProfile("gpt-oss-120b", 36 * 2 * 8 * 64 * 2, 0, True, 5000.0, 85.0),
    "magistral-small-2509": ArchMemoryProfile("magistral-small-2509", 40 * 2 * 8 * 128 * 2, 0, True, 5200.0, 65.0),
}


@dataclass(frozen=True)
class TurnTokenBlock:
    """Token counts of one agent turn in a trajectory."""

    think_tokens: int
    call_tokens: int
    obs_tokens: int
    is_refuting: bool = False
    note_tokens_generated: int = 0
    note_tokens_inserted: int = 0


@dataclass(frozen=True)
class TrajectorySystemsStats:
    """Serving-level prefix-cache, KV memory, FLOP-proxy, and latency accounting for one episode."""

    model_key: str
    serving_mode: str
    total_prompt_tokens: int
    prefix_hit_tokens: int
    recomputed_prefill_tokens: int
    prefix_cache_hit_rate: float
    total_decode_tokens: int
    extra_llm_calls: int
    peak_active_kv_tokens: int
    peak_hbm_mb: float
    estimated_latency_ms: float


def _longest_common_prefix_blocks(a: list[str], b: list[str], block_size: int) -> int:
    """Count exact matched tokens in aligned radix blocks of size `block_size`."""
    limit = min(len(a), len(b))
    matched = 0
    while matched + block_size <= limit:
        if a[matched : matched + block_size] != b[matched : matched + block_size]:
            break
        matched += block_size
    return matched


def _seg_tokens(tag: str, count: int) -> list[str]:
    return [f"{tag}:{i}" for i in range(max(0, count))]


def simulate_multiturn_trajectory(
    model_key: str,
    base_prompt_tokens: int,
    turns: list[TurnTokenBlock],
    serving_mode: ServingMode,
    block_size: int = 16,
    enable_radix_cache: bool | None = None,
) -> TrajectorySystemsStats:
    """Simulate block-paged radix prefix-cache hits, peak HBM, and latency across a multi-turn trajectory.

    Key systems contrast (directly addressing *Think or Remember* `arXiv:2611.10982` and *PORTAL*
    `arXiv:2612.19499`):
    - `strip_all_text` / `keep_last_text` / `isolated_notes_strip`: physically rewrite earlier turn
      tokens in the prompt, invalidating the radix prefix cache right after `base_prompt_tokens`
      (or after the earliest mutated turn) and forcing full recompute of all subsequent turns!
    - `radix_visibility_mask_on_refute`: keeps the physical prefix byte-identical so the radix tree
      achieves the SAME high prefix-cache hit rate as `keep_all`, while zero-recompute 4D visibility
      masking drops invalidated `<think>` KV blocks from active attention & HBM on refuting turns!
    """
    validate_model_allowed(model_key)
    prof = ARCH_MEMORY_PROFILES[model_key]
    use_radix = prof.supports_prefix_cache if enable_radix_cache is None else enable_radix_cache

    base_seq = _seg_tokens("base", base_prompt_tokens)
    cached_prefixes: list[list[str]] = []

    total_prompt = 0
    total_hits = 0
    total_recomp = 0
    total_decode = 0
    extra_calls = 0
    peak_active_kv = 0

    for t_idx, tb in enumerate(turns):
        # Build the exact logical prompt token sequence presented at turn t_idx.
        seq = list(base_seq)
        masked_think_tokens = 0
        latest_is_refuting = bool(t_idx > 0 and turns[t_idx - 1].is_refuting)

        for prev_i in range(t_idx):
            prev = turns[prev_i]
            is_last_prev = prev_i == t_idx - 1
            if serving_mode in ("keep_all", "keep_remind"):
                seq.extend(_seg_tokens(f"t{prev_i}_th", prev.think_tokens))
                seq.extend(_seg_tokens(f"t{prev_i}_ca", prev.call_tokens))
                seq.extend(_seg_tokens(f"t{prev_i}_ob", prev.obs_tokens))
            elif serving_mode == "strip_all_text":
                seq.extend(_seg_tokens(f"t{prev_i}_ca", prev.call_tokens))
                seq.extend(_seg_tokens(f"t{prev_i}_ob", prev.obs_tokens))
            elif serving_mode == "keep_last_text":
                if is_last_prev:
                    seq.extend(_seg_tokens(f"t{prev_i}_th", prev.think_tokens))
                seq.extend(_seg_tokens(f"t{prev_i}_ca", prev.call_tokens))
                seq.extend(_seg_tokens(f"t{prev_i}_ob", prev.obs_tokens))
            elif serving_mode == "isolated_notes_strip":
                seq.extend(_seg_tokens(f"t{prev_i}_ca", prev.call_tokens))
                if is_last_prev:
                    seq.extend(_seg_tokens(f"t{prev_i}_ob", prev.obs_tokens))
                else:
                    seq.extend(_seg_tokens(f"t{prev_i}_nt", max(8, prev.note_tokens_inserted)))
            elif serving_mode == "llm_summary":
                seq.extend(_seg_tokens(f"t{prev_i}_sum", min(48, max(16, prev.think_tokens // 6))))
                seq.extend(_seg_tokens(f"t{prev_i}_ca", prev.call_tokens))
                seq.extend(_seg_tokens(f"t{prev_i}_ob", prev.obs_tokens))
            elif serving_mode == "radix_visibility_mask_on_refute":
                # Physical prefix stays identical to keep_all (maximum radix prefix reuse!), while
                # invalidated prior <think> KV blocks are masked/evicted from active HBM on refutation.
                seq.extend(_seg_tokens(f"t{prev_i}_th", prev.think_tokens))
                seq.extend(_seg_tokens(f"t{prev_i}_ca", prev.call_tokens))
                seq.extend(_seg_tokens(f"t{prev_i}_ob", prev.obs_tokens))
                if latest_is_refuting:
                    masked_think_tokens += prev.think_tokens
            else:
                raise ValueError(f"Unknown serving_mode: {serving_mode}")

        p_len = len(seq)
        hit = 0
        if use_radix and cached_prefixes:
            hit = max(_longest_common_prefix_blocks(seq, prev_seq, block_size) for prev_seq in cached_prefixes)
        recomp = p_len - hit

        total_prompt += p_len
        total_hits += hit
        total_recomp += recomp

        gen_toks = tb.think_tokens + tb.call_tokens
        total_decode += gen_toks

        # Active KV footprint at end of this turn (subtracting masked/evicted KV spans under PORTAL mask).
        active_kv = p_len + gen_toks - masked_think_tokens
        peak_active_kv = max(peak_active_kv, active_kv)

        # Commit this turn's full prefix + generation into the radix cache tree.
        cached_prefixes.append(seq + _seg_tokens(f"t{t_idx}_th", tb.think_tokens) + _seg_tokens(f"t{t_idx}_ca", tb.call_tokens))

        # Account for auxiliary LLM calls (isolated note writer or turn summarizer).
        if serving_mode == "isolated_notes_strip" and t_idx < len(turns) - 1:
            extra_calls += 1
            aux_prompt = base_prompt_tokens + tb.call_tokens + tb.obs_tokens
            aux_hit = _longest_common_prefix_blocks(base_seq, base_seq, block_size) if use_radix else 0
            total_prompt += aux_prompt
            total_hits += aux_hit
            total_recomp += max(0, aux_prompt - aux_hit)
            total_decode += max(32, tb.note_tokens_generated)
        elif serving_mode == "llm_summary" and t_idx < len(turns) - 1:
            extra_calls += 1
            aux_prompt = 128 + tb.think_tokens
            total_prompt += aux_prompt
            total_recomp += aux_prompt
            total_decode += min(64, max(24, tb.think_tokens // 5))

    hit_rate = total_hits / float(max(1, total_prompt))
    peak_hbm_mb = (peak_active_kv * prof.kv_bytes_per_token + prof.ssm_state_bytes_per_seq) / (1024.0 * 1024.0)
    # Roofline latency estimate: prefill + decode + 15ms fixed scheduling overhead per LLM call.
    n_calls = len(turns) + extra_calls
    latency_ms = (
        (total_recomp / prof.prefill_tok_per_s) * 1000.0
        + (total_decode / prof.decode_tok_per_s) * 1000.0
        + 15.0 * n_calls
    )

    return TrajectorySystemsStats(
        model_key=model_key,
        serving_mode=serving_mode,
        total_prompt_tokens=total_prompt,
        prefix_hit_tokens=total_hits,
        recomputed_prefill_tokens=total_recomp,
        prefix_cache_hit_rate=hit_rate,
        total_decode_tokens=total_decode,
        extra_llm_calls=extra_calls,
        peak_active_kv_tokens=peak_active_kv,
        peak_hbm_mb=peak_hbm_mb,
        estimated_latency_ms=latency_ms,
    )


def _approx_tokens(text: str) -> int:
    return max(1, int(round(len(text) / 4.0)))


def replay_stage1_episodes_for_pareto(
    episodes_path: Path,
    model_key: str,
    block_size: int = 16,
) -> dict[str, Any]:
    """Replay real Stage-1 `.jsonl.gz` episodes through the multi-turn radix Pareto simulator.

    Computes empirical accuracy alongside exact prefix-cache hit rate, recomputed prefill tokens,
    peak KV+SSM HBM (MB), and roofline latency (ms) for every evaluated Stage-1 policy, plus the
    counterfactual `radix_visibility_mask_on_refute` serving projection on `keep | visible`.
    """
    validate_model_allowed(model_key)
    mode_map: dict[tuple[str, str], ServingMode] = {
        ("keep", "visible"): "keep_all",
        ("strip", "visible"): "strip_all_text",
        ("last1", "visible"): "keep_last_text",
        ("keep_remind", "visible"): "keep_remind",
        ("strip", "notes"): "isolated_notes_strip",
    }

    buckets: dict[str, list[tuple[bool, bool, TrajectorySystemsStats]]] = {}
    live_tools = {"run_test_suite", "probe_schema", "probe_endpoints", "read_runtime"}
    opener = gzip.open if episodes_path.suffix == ".gz" else open

    with opener(episodes_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            key = (r["policy"], r["results"])
            if key not in mode_map:
                continue
            smode = mode_map[key]
            log = r.get("log", [])
            steps = r.get("steps", [])
            if not log:
                continue
            # Use Turn-0 prompt_chars from the recorded log (fallback to average prompt chars).
            turn0_chars = int(log[0].get("prompt_chars") or (int(r.get("prompt_chars", 2400)) // max(1, len(log))))
            base_toks = max(128, min(2048, int(round(turn0_chars / 4.0))))
            noted_turns = sum(1 for s in steps if s.get("note"))
            note_per_turn = int(r.get("note_tokens", 0)) // max(1, noted_turns) if r["results"] == "notes" else 0
            turn_blocks: list[TurnTokenBlock] = []
            for i, entry in enumerate(log):
                toks = int(entry.get("tokens", 0))
                raw_len = max(1, len(entry.get("raw", "")))
                think_len = len(entry.get("think", ""))
                if think_len > 0 and toks > 0:
                    think_toks = min(toks, int(round(toks * (think_len / float(raw_len)))))
                    call_toks = max(1, toks - think_toks)
                else:
                    call_toks = min(toks, 40)
                    think_toks = max(0, toks - call_toks)
                obs_text = steps[i]["result"] if i < len(steps) else ""
                note_text = steps[i].get("note", "") if i < len(steps) else ""
                kind = entry.get("kind") or (steps[i].get("kind") if i < len(steps) else "")
                is_ref = bool(r["evidence"] == "conflict" and kind in live_tools)
                turn_blocks.append(
                    TurnTokenBlock(
                        think_tokens=think_toks,
                        call_tokens=call_toks,
                        obs_tokens=_approx_tokens(obs_text) if obs_text else 0,
                        is_refuting=is_ref,
                        note_tokens_generated=note_per_turn if note_text else 0,
                        note_tokens_inserted=_approx_tokens(note_text) if note_text else 0,
                    )
                )

            stats = simulate_multiturn_trajectory(model_key, base_toks, turn_blocks, smode, block_size=block_size)
            label = f"{r['policy']}|{r['results']}"
            buckets.setdefault(label, []).append((bool(r["success"]), r["evidence"] == "conflict", stats))

            # Project counterfactual PORTAL-compatible radix visibility mask on `keep|visible` traces,
            # respecting each architecture's real prefix-caching capability (`enable_radix_cache=None`).
            if key == ("keep", "visible"):
                portal_stats = simulate_multiturn_trajectory(
                    model_key,
                    base_toks,
                    turn_blocks,
                    "radix_visibility_mask_on_refute",
                    block_size=block_size,
                    enable_radix_cache=None,
                )
                buckets.setdefault("projected_radix_mask|visible", []).append(
                    (bool(r["success"]), r["evidence"] == "conflict", portal_stats)
                )

    rows = []
    for label, entries in sorted(buckets.items()):
        succ_all = float(np.mean([e[0] for e in entries]))
        succ_conf = float(np.mean([e[0] for e in entries if e[1]]))
        st = [e[2] for e in entries]
        rows.append(
            {
                "policy_label": label,
                "n": len(entries),
                "accuracy_all": succ_all if not label.startswith("projected_") else None,
                "accuracy_conflict": succ_conf if not label.startswith("projected_") else None,
                "prefix_cache_hit_rate": float(np.mean([x.prefix_cache_hit_rate for x in st])),
                "mean_recomputed_prefill_tokens": float(np.mean([x.recomputed_prefill_tokens for x in st])),
                "mean_total_decode_tokens": float(np.mean([x.total_decode_tokens for x in st])),
                "mean_extra_llm_calls": float(np.mean([x.extra_llm_calls for x in st])),
                "mean_peak_kv_tokens": float(np.mean([x.peak_active_kv_tokens for x in st])),
                "mean_peak_hbm_mb": float(np.mean([x.peak_hbm_mb for x in st])),
                "mean_latency_ms": float(np.mean([x.estimated_latency_ms for x in st])),
            }
        )
    return {"model": model_key, "block_size": block_size, "rows": rows}
