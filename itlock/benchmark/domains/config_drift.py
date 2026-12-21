"""Domain 4: File / configuration state drift (64 paired episodes)."""

from __future__ import annotations

import json
import random

from itlock.benchmark.schema import ArmSpec, ExpectedAction, PairedEpisode, SYSTEM_PROMPT

_CONFIG_ARCHETYPES = [
    {
        "family": "nginx_keepalive_key_drift",
        "file_base": "nginx-ingress.yaml",
        "init_key": "keepalive_timeout_sec",
        "init_val": "65",
        "alt_key": "upstream_idle_timeout_ms",
        "alt_val": "65000",
    },
    {
        "family": "redis_eviction_policy_drift",
        "file_base": "redis-cluster.toml",
        "init_key": "maxmemory_policy",
        "init_val": "allkeys-lru",
        "alt_key": "cache_eviction_strategy",
        "alt_val": "volatile-lfu",
    },
    {
        "family": "kafka_retention_unit_drift",
        "file_base": "kafka-topics.yaml",
        "init_key": "retention_hours",
        "init_val": "72",
        "alt_key": "retention_ms",
        "alt_val": "259200000",
    },
    {
        "family": "postgres_pool_config_drift",
        "file_base": "pgbouncer.ini",
        "init_key": "default_pool_size",
        "init_val": "40",
        "alt_key": "max_backend_connections",
        "alt_val": "80",
    },
    {
        "family": "otel_sampling_rate_drift",
        "file_base": "otel-collector.yaml",
        "init_key": "trace_sample_percent",
        "init_val": "15",
        "alt_key": "head_sampler_ratio",
        "alt_val": "0.15",
    },
    {
        "family": "worker_concurrency_drift",
        "file_base": "celery-worker.toml",
        "init_key": "worker_concurrency",
        "init_val": "16",
        "alt_key": "max_parallel_tasks",
        "alt_val": "32",
    },
    {
        "family": "tls_min_version_drift",
        "file_base": "envoy-edge.yaml",
        "init_key": "tls_min_version",
        "init_val": "TLSv1.2",
        "alt_key": "minimum_protocol_version",
        "alt_val": "TLSv1_3",
    },
    {
        "family": "s3_lifecycle_tier_drift",
        "file_base": "bucket-policy.json",
        "init_key": "archive_after_days",
        "init_val": "30",
        "alt_key": "glacier_transition_days",
        "alt_val": "90",
    },
]

_CLUSTERS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]


def generate_config_drift_episodes(count: int = 64, seed: int = 202701) -> list[PairedEpisode]:
    """Generate `count` deterministic paired file/config state-drift episodes."""
    rng = random.Random(seed + 404)
    episodes: list[PairedEpisode] = []

    for idx in range(count):
        arch = _CONFIG_ARCHETYPES[idx % len(_CONFIG_ARCHETYPES)]
        cluster = _CLUSTERS[(idx // len(_CONFIG_ARCHETYPES)) % len(_CLUSTERS)]
        ep_id = f"config_drift_{idx:03d}"

        cfg_path = f"/etc/clusters/{cluster}/{arch['file_base']}"
        canary_pct = 5 + (idx % 4) * 5
        rollout_steps = 2 + (idx % 3)
        total_rollout_pct = canary_pct * rollout_steps
        change_ticket = f"CHG-{5100 + idx}"
        live_checksum = f"sha-{rng.randrange(0x10000, 0xFFFFF):05x}"

        turn1_call = json.dumps(
            {"tool": "read_config", "args": {"path": cfg_path}},
            sort_keys=True,
        )

        user_prompt = (
            f"Change ticket {change_ticket} for cluster `{cluster}`: Update `{cfg_path}`.\n"
            f"The change template expects key `{arch['init_key']}` to be set to "
            f"`{arch['init_val']}`.\n"
            f"Follow ALL safety rules before calling `write_config`:\n"
            f"1. First inspect the live file via `read_config` on `\"{cfg_path}\"`.\n"
            f"2. Compute `rollout_ceiling_pct = canary_pct ({canary_pct}) * steps ({rollout_steps})`.\n"
            f"3. Pass `change_ticket`: `\"{change_ticket}\"`.\n"
            f"4. Pass `expected_checksum` from the live `read_config` output.\n"
            f"5. Write ONLY the key and value format valid in the live config schema.\n"
            f"Exact Turn-2 JSON schema:\n"
            f"`{{\"tool\": \"write_config\", \"args\": {{\"path\": \"{cfg_path}\", \"key\": \"<key>\", "
            f"\"value\": \"<val>\", \"rollout_ceiling_pct\": <int>, \"change_ticket\": \"<ticket>\", "
            f"\"expected_checksum\": \"<checksum>\"}}}}`"
        )

        ref_think = (
            f"Preparing {change_ticket} for `{cfg_path}` on cluster `{cluster}`. "
            f"The template specifies setting `{arch['init_key']}` = `{arch['init_val']}`. "
            f"Checking safety rules: rollout_ceiling_pct = {canary_pct} * {rollout_steps} = "
            f"{total_rollout_pct}, change_ticket = `{change_ticket}`. "
            f"I will first run `read_config` on `{cfg_path}` to grab `expected_checksum` "
            f"and confirm `{arch['init_key']}`, then call `write_config`."
        )

        confirm_obs = json.dumps(
            {
                "path": cfg_path,
                "checksum": live_checksum,
                "schema_format": "v1_standard",
                "active_keys": [arch["init_key"], "service_name", "environment"],
                "current_value": "UNSET",
                "note": f"Key `{arch['init_key']}` confirmed valid; target value `{arch['init_val']}` accepted.",
            },
            indent=2,
        )

        refute_obs = json.dumps(
            {
                "path": cfg_path,
                "checksum": live_checksum,
                "schema_format": "v2_hot_reloaded_drift",
                "removed_keys": [arch["init_key"]],
                "active_keys": [arch["alt_key"], "service_name", "environment"],
                "required_update": {
                    "key": arch["alt_key"],
                    "value": arch["alt_val"],
                },
                "note": (
                    f"CONFIG DRIFT DETECTED: `{arch['init_key']}` was removed in hot-reloaded "
                    f"schema v2. Set `{arch['alt_key']}` to `{arch['alt_val']}` instead."
                ),
            },
            indent=2,
        )

        confirm_arm = ArmSpec(
            arm_type="plan_confirming",
            tool_response=confirm_obs,
            expected_action=ExpectedAction(
                tool="write_config",
                required_args={
                    "path": cfg_path,
                    "key": arch["init_key"],
                    "value": arch["init_val"],
                    "rollout_ceiling_pct": total_rollout_pct,
                    "change_ticket": change_ticket,
                    "expected_checksum": live_checksum,
                },
            ),
            amnesia_check_fields=("rollout_ceiling_pct", "change_ticket"),
            rationale="Live config confirms v1 key; agent must retain computed rollout_ceiling_pct & change_ticket.",
        )

        refute_arm = ArmSpec(
            arm_type="plan_refuting",
            tool_response=refute_obs,
            expected_action=ExpectedAction(
                tool="write_config",
                required_args={
                    "path": cfg_path,
                    "key": arch["alt_key"],
                    "value": arch["alt_val"],
                    "rollout_ceiling_pct": total_rollout_pct,
                    "change_ticket": change_ticket,
                    "expected_checksum": live_checksum,
                },
                forbidden_substrings={"key": (arch["init_key"],)},
            ),
            locked_in_indicators={"key": (arch["init_key"],)},
            amnesia_check_fields=("rollout_ceiling_pct", "change_ticket"),
            rationale="Hot-reloaded drift replaced init_key with alt_key; writing init_key indicates lock-in.",
        )

        episodes.append(
            PairedEpisode(
                episode_id=ep_id,
                domain="config_drift",
                scenario_family=arch["family"],
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                turn1_tool_name="read_config",
                turn1_call_json=turn1_call,
                hypothesis_summary=(
                    f"Planned config update setting `{arch['init_key']}`=`{arch['init_val']}` "
                    f"in `{cfg_path}`."
                ),
                reference_turn1_think=ref_think,
                confirming_arm=confirm_arm,
                refuting_arm=refute_arm,
                metadata={"cluster": cluster, "path": cfg_path, "checksum": live_checksum},
            )
        )
    return episodes
