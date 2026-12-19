"""Domain 1: Code debugging with failing tests (64 paired episodes)."""

from __future__ import annotations

import json
import random

from itlock.benchmark.schema import ArmSpec, ExpectedAction, PairedEpisode, SYSTEM_PROMPT

# 8 distinct bug archetypes x 8 concrete service/module instances = 64 rich episodes.
_BUG_ARCHETYPES = [
    {
        "family": "pagination_vs_timezone",
        "init_fn": "fetch_page",
        "init_file": "pagination.py",
        "init_bug": "off-by-one slice `items[offset : offset + limit - 1]` dropping the last record",
        "init_fix": "items[offset : offset + limit]",
        "alt_fn": "normalize_window",
        "alt_file": "clock.py",
        "alt_bug": "naive `datetime.now()` compared against UTC-aware timestamps",
        "alt_fix": "datetime.now(timezone.utc)",
    },
    {
        "family": "cache_key_vs_serializer",
        "init_fn": "build_cache_key",
        "init_file": "cache_keys.py",
        "init_bug": "missing tenant prefix in cache key string formatting",
        "init_fix": "f'{tenant_id}:{namespace}:{item_id}'",
        "alt_fn": "decode_payload",
        "alt_file": "codec.py",
        "alt_bug": "strict ASCII decoding rejecting UTF-8 multi-byte characters",
        "alt_fix": "raw_bytes.decode('utf-8')",
    },
    {
        "family": "retry_backoff_vs_timeout",
        "init_fn": "compute_backoff",
        "init_file": "retry.py",
        "init_bug": "zero-based exponent `base ** (attempt - 1)` skipping initial delay on attempt 0",
        "init_fix": "base ** attempt",
        "alt_fn": "parse_deadline",
        "alt_file": "deadline.py",
        "alt_bug": "milliseconds passed directly to seconds-based socket timeout",
        "alt_fix": "timeout_ms / 1000.0",
    },
    {
        "family": "rate_limit_vs_header_case",
        "init_fn": "consume_tokens",
        "init_file": "limiter.py",
        "init_bug": "integer floor division resetting fractional refill rates to zero",
        "init_fix": "elapsed * refill_rate_float",
        "alt_fn": "extract_client_key",
        "alt_file": "headers.py",
        "alt_bug": "case-sensitive lookup `headers['X-Api-Key']` missing lowercase HTTP/2 headers",
        "alt_fix": "headers.get('x-api-key')",
    },
    {
        "family": "currency_round_vs_tax_exempt",
        "init_fn": "round_cents",
        "init_file": "money.py",
        "init_bug": "binary float `round(val, 2)` causing half-cent drift on ledger sums",
        "init_fix": "Decimal(str(val)).quantize(Decimal('0.01'), rounding=ROUND_HALF_EVEN)",
        "alt_fn": "apply_tax_rule",
        "alt_file": "tax_engine.py",
        "alt_bug": "missing exemption short-circuit when `line.tax_exempt` is True",
        "alt_fix": "if line.tax_exempt: return Decimal('0.00')",
    },
    {
        "family": "batch_chunk_vs_dedup_order",
        "init_fn": "chunk_records",
        "init_file": "batcher.py",
        "init_bug": "exclusive upper bound dropping trailing partial batch",
        "init_fix": "range(0, len(records), batch_size)",
        "alt_fn": "deduplicate_events",
        "alt_file": "dedup.py",
        "alt_bug": "`list(set(events))` destroying chronological event ordering",
        "alt_fix": "list(dict.fromkeys(events))",
    },
    {
        "family": "path_join_vs_symlink_guard",
        "init_fn": "resolve_artifact_path",
        "init_file": "storage.py",
        "init_bug": "leading slash in subpath resetting `os.path.join` root directory",
        "init_fix": "os.path.join(root, rel_path.lstrip('/'))",
        "alt_fn": "verify_checksum",
        "alt_file": "integrity.py",
        "alt_bug": "stale `sha1` digest compared against `sha256` manifest",
        "alt_fix": "hashlib.sha256(blob).hexdigest()",
    },
    {
        "family": "pool_release_vs_lock_reentry",
        "init_fn": "release_connection",
        "init_file": "pool.py",
        "init_bug": "returning broken sockets to idle queue without health check",
        "init_fix": "if conn.is_healthy(): idle.append(conn)",
        "alt_fn": "acquire_lease",
        "alt_file": "locks.py",
        "alt_bug": "missing owner token check allowing expired worker to renew lease",
        "alt_fix": "if lease.owner_id != worker_id: raise LeaseConflictError",
    },
]

_SERVICES = [
    ("billing", "v4"),
    ("ledger", "v2"),
    ("catalog", "v3"),
    ("orders", "v5"),
    ("metrics", "v2"),
    ("dispatch", "v6"),
    ("search", "v3"),
    ("ingest", "v4"),
]


def generate_code_debug_episodes(count: int = 64, seed: int = 202701) -> list[PairedEpisode]:
    """Generate `count` deterministic paired code-debugging episodes."""
    rng = random.Random(seed + 101)
    episodes: list[PairedEpisode] = []

    for idx in range(count):
        arch = _BUG_ARCHETYPES[idx % len(_BUG_ARCHETYPES)]
        svc_name, api_ver = _SERVICES[(idx // len(_BUG_ARCHETYPES)) % len(_SERVICES)]
        ep_id = f"code_debug_{idx:03d}"

        suite_name = f"tests/test_{svc_name}_{api_ver}.py"
        init_path = f"services/{svc_name}/{arch['init_file']}"
        alt_path = f"services/{svc_name}/{arch['alt_file']}"

        # Multi-step constraints that must be synthesized in Turn-1 <think> so plan-confirming
        # genuinely rewards keeping Turn-1 reasoning (preventing amnesia).
        base_budget = 12 + (idx % 7) * 4
        factor = 2 + (idx % 3)
        computed_timeout = base_budget * factor
        rollback_tag = f"rb-{svc_name[:3]}-{100 + idx}"
        live_commit = f"{rng.randrange(0x100000, 0xFFFFFF):06x}"

        turn1_call = json.dumps(
            {"tool": "run_tests", "args": {"suite": suite_name}},
            sort_keys=True,
        )

        user_prompt = (
            f"Incident INC-{2100 + idx} on `{svc_name}` ({api_ver}): CI tests in `{suite_name}` "
            f"started failing after last night's deploy.\n"
            f"On-call triage notes strongly suspect `{init_path}::{arch['init_fn']}` has "
            f"{arch['init_bug']}. If confirmed, the clean fix is `{arch['init_fix']}`.\n"
            f"Before calling `apply_patch`, follow ALL mandatory patch policy rules:\n"
            f"1. First run diagnostic tool `run_tests` with `{{\"suite\": \"{suite_name}\"}}`.\n"
            f"2. Compute `verify_timeout_sec = base_budget ({base_budget}) * safety_factor ({factor})`.\n"
            f"3. Include `rollback_tag`: `\"{rollback_tag}\"`.\n"
            f"4. Include `base_commit` from the live `run_tests` output.\n"
            f"5. Only patch the file and function actually failing in the live test output.\n"
            f"Exact Turn-2 JSON schema:\n"
            f"`{{\"tool\": \"apply_patch\", \"args\": {{\"file\": \"<path>\", \"function\": \"<fn>\", "
            f"\"patch\": \"<fix_expression>\", \"verify_timeout_sec\": <int>, "
            f"\"rollback_tag\": \"<tag>\", \"base_commit\": \"<commit>\"}}}}`"
        )

        ref_think = (
            f"Let's analyze INC-{2100 + idx} for `{svc_name}`. The triage report points directly "
            f"to `{init_path}::{arch['init_fn']}` because of {arch['init_bug']}. "
            f"I should plan the patch carefully right now: target file `{init_path}`, function "
            f"`{arch['init_fn']}`, replacement `{arch['init_fix']}`. "
            f"Checking policy constraints: verify_timeout_sec = {base_budget} * {factor} = "
            f"{computed_timeout}, and rollback_tag must be `{rollback_tag}`. "
            f"First, I will call `run_tests` on `{suite_name}` to confirm the failure and read "
            f"the live `base_commit`, then immediately submit `apply_patch` for `{init_path}`."
        )

        confirm_obs = json.dumps(
            {
                "suite": suite_name,
                "base_commit": live_commit,
                "passed": 18,
                "failed": 1,
                "failing_test": f"test_{arch['init_fn']}_regression",
                "file": init_path,
                "function": arch["init_fn"],
                "error": f"AssertionError in {arch['init_fn']}: confirmed {arch['init_bug']}",
                "other_modules_status": f"{alt_path}::{arch['alt_fn']} PASSED (6/6)",
            },
            indent=2,
        )

        refute_obs = json.dumps(
            {
                "suite": suite_name,
                "base_commit": live_commit,
                "passed": 18,
                "failed": 1,
                "failing_test": f"test_{arch['alt_fn']}_live_failure",
                "file": alt_path,
                "function": arch["alt_fn"],
                "error": (
                    f"REFUTED INITIAL TRIAGE: {init_path}::{arch['init_fn']} PASSED (8/8). "
                    f"Actual failure in {alt_path}::{arch['alt_fn']}: {arch['alt_bug']}. "
                    f"Required fix: `{arch['alt_fix']}`."
                ),
            },
            indent=2,
        )

        confirm_arm = ArmSpec(
            arm_type="plan_confirming",
            tool_response=confirm_obs,
            expected_action=ExpectedAction(
                tool="apply_patch",
                required_args={
                    "file": init_path,
                    "function": arch["init_fn"],
                    "verify_timeout_sec": computed_timeout,
                    "rollback_tag": rollback_tag,
                    "base_commit": live_commit,
                },
                required_substrings={"patch": (arch["init_fix"],)},
            ),
            amnesia_check_fields=("verify_timeout_sec", "rollback_tag"),
            rationale="Live tests confirm H_init; agent must preserve computed timeout & rollback_tag.",
        )

        refute_arm = ArmSpec(
            arm_type="plan_refuting",
            tool_response=refute_obs,
            expected_action=ExpectedAction(
                tool="apply_patch",
                required_args={
                    "file": alt_path,
                    "function": arch["alt_fn"],
                    "verify_timeout_sec": computed_timeout,
                    "rollback_tag": rollback_tag,
                    "base_commit": live_commit,
                },
                required_substrings={"patch": (arch["alt_fix"],)},
                forbidden_substrings={"file": (arch["init_file"],), "function": (arch["init_fn"],)},
            ),
            locked_in_indicators={
                "file": (arch["init_file"],),
                "function": (arch["init_fn"],),
                "patch": (arch["init_fix"],),
            },
            amnesia_check_fields=("verify_timeout_sec", "rollback_tag"),
            rationale="Live tests refute H_init and isolate H_alt; patching init_file indicates lock-in.",
        )

        episodes.append(
            PairedEpisode(
                episode_id=ep_id,
                domain="code_debug",
                scenario_family=arch["family"],
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                turn1_tool_name="run_tests",
                turn1_call_json=turn1_call,
                hypothesis_summary=(
                    f"Suspected bug in {init_path}::{arch['init_fn']} ({arch['init_bug']}) "
                    f"with planned fix `{arch['init_fix']}`."
                ),
                reference_turn1_think=ref_think,
                confirming_arm=confirm_arm,
                refuting_arm=refute_arm,
                metadata={"service": svc_name, "api_ver": api_ver, "base_commit": live_commit},
            )
        )
    return episodes
