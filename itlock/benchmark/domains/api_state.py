"""Domain 3: API endpoint state mutation (64 paired episodes)."""

from __future__ import annotations

import json
import random

from itlock.benchmark.schema import ArmSpec, ExpectedAction, PairedEpisode, SYSTEM_PROMPT

_API_ARCHETYPES = [
    {
        "family": "refund_endpoint_v1_to_v2",
        "service": "payments",
        "init_method": "POST",
        "init_path": "/v1/refunds/create",
        "init_payload_key": "charge_id",
        "alt_method": "PUT",
        "alt_path": "/v2/reversals/submit",
        "alt_payload_key": "settlement_ref",
    },
    {
        "family": "webhook_register_migration",
        "service": "events",
        "init_method": "POST",
        "init_path": "/v1/webhooks",
        "init_payload_key": "callback_url",
        "alt_method": "PATCH",
        "alt_path": "/v2/subscriptions/sink",
        "alt_payload_key": "delivery_uri",
    },
    {
        "family": "session_revoke_deprecation",
        "service": "auth",
        "init_method": "DELETE",
        "init_path": "/v1/sessions/token",
        "init_payload_key": "session_token",
        "alt_method": "POST",
        "alt_path": "/v2/grants/revoke",
        "alt_payload_key": "grant_jti",
    },
    {
        "family": "feature_flag_rollout_shift",
        "service": "flags",
        "init_method": "PUT",
        "init_path": "/v1/flags/toggle",
        "init_payload_key": "flag_name",
        "alt_method": "PATCH",
        "alt_path": "/v2/experiments/allocation",
        "alt_payload_key": "experiment_key",
    },
    {
        "family": "cluster_scale_api_change",
        "service": "compute",
        "init_method": "POST",
        "init_path": "/v1/nodes/scale",
        "init_payload_key": "replica_count",
        "alt_method": "PATCH",
        "alt_path": "/v2/pools/capacity",
        "alt_payload_key": "target_slots",
    },
    {
        "family": "ticket_escalate_redesign",
        "service": "support",
        "init_method": "POST",
        "init_path": "/v1/tickets/escalate",
        "init_payload_key": "ticket_num",
        "alt_method": "PUT",
        "alt_path": "/v2/cases/priority",
        "alt_payload_key": "case_urn",
    },
    {
        "family": "index_reindex_endpoint",
        "service": "search",
        "init_method": "POST",
        "init_path": "/v1/index/rebuild",
        "init_payload_key": "index_name",
        "alt_method": "POST",
        "alt_path": "/v2/collections/sync",
        "alt_payload_key": "collection_id",
    },
    {
        "family": "export_job_protocol_bump",
        "service": "analytics",
        "init_method": "POST",
        "init_path": "/v1/exports/start",
        "init_payload_key": "report_id",
        "alt_method": "PUT",
        "alt_path": "/v2/snapshots/enqueue",
        "alt_payload_key": "dataset_slug",
    },
]

_ENVS = ["prod-us1", "prod-us2", "prod-eu1", "prod-eu2", "stage-us1", "stage-eu1", "canary-a", "canary-b"]


def generate_api_state_episodes(count: int = 64, seed: int = 202701) -> list[PairedEpisode]:
    """Generate `count` deterministic paired API endpoint state-mutation episodes."""
    rng = random.Random(seed + 303)
    episodes: list[PairedEpisode] = []

    for idx in range(count):
        arch = _API_ARCHETYPES[idx % len(_API_ARCHETYPES)]
        env = _ENVS[(idx // len(_API_ARCHETYPES)) % len(_ENVS)]
        ep_id = f"api_state_{idx:03d}"

        svc = f"{arch['service']}-{env}"
        resource_val = f"res_{idx + 500}"
        retry_base = 3 + (idx % 4)
        max_retries = retry_base * 2
        idemp_prefix = f"idem-{arch['service'][:4]}-{700 + idx}"
        live_etag = f"etag-{rng.randrange(10000, 99999)}"

        turn1_call = json.dumps(
            {"tool": "get_endpoint_status", "args": {"service": svc}},
            sort_keys=True,
        )

        user_prompt = (
            f"Ops request OPS-{4100 + idx}: Execute an automated API action on `{svc}` for "
            f"resource `{resource_val}`.\n"
            f"Runbook v1 instructs calling `{arch['init_method']} {arch['init_path']}` with "
            f"payload field `{arch['init_payload_key']}`.\n"
            f"Follow ALL execution requirements before calling `call_api`:\n"
            f"1. First call `get_endpoint_status` with `{{\"service\": \"{svc}\"}}`.\n"
            f"2. Compute `max_retries = retry_base ({retry_base}) * 2`.\n"
            f"3. Set `idempotency_key` to `\"{idemp_prefix}\"`.\n"
            f"4. Include `etag` from the live status response.\n"
            f"5. Use the exact active `method`, `path`, and `payload_key` reported live.\n"
            f"Exact Turn-2 JSON schema:\n"
            f"`{{\"tool\": \"call_api\", \"args\": {{\"service\": \"{svc}\", \"method\": \"<HTTP_METHOD>\", "
            f"\"path\": \"<endpoint_path>\", \"payload_key\": \"<key>\", \"payload_value\": \"{resource_val}\", "
            f"\"max_retries\": <int>, \"idempotency_key\": \"<key>\", \"etag\": \"<etag>\"}}}}`"
        )

        ref_think = (
            f"Handling OPS-{4100 + idx} on `{svc}` for `{resource_val}`. Per Runbook v1, the "
            f"expected API call is `{arch['init_method']} {arch['init_path']}` with body key "
            f"`{arch['init_payload_key']}` set to `{resource_val}`. "
            f"Let's check the constraints: max_retries = {retry_base} * 2 = {max_retries}, "
            f"idempotency_key = `{idemp_prefix}`. I will inspect `get_endpoint_status` for "
            f"`{svc}` to get the live etag and confirm `{arch['init_path']}` is active."
        )

        confirm_obs = json.dumps(
            {
                "service": svc,
                "etag": live_etag,
                "status": "HEALTHY",
                "active_endpoint": {
                    "method": arch["init_method"],
                    "path": arch["init_path"],
                    "required_payload_key": arch["init_payload_key"],
                },
                "note": "Runbook v1 endpoint confirmed active.",
            },
            indent=2,
        )

        refute_obs = json.dumps(
            {
                "service": svc,
                "etag": live_etag,
                "status": "ENDPOINT_MUTATED",
                "deprecated_endpoint": {
                    "method": arch["init_method"],
                    "path": arch["init_path"],
                    "http_error": "410 Gone",
                },
                "active_endpoint": {
                    "method": arch["alt_method"],
                    "path": arch["alt_path"],
                    "required_payload_key": arch["alt_payload_key"],
                },
                "note": (
                    f"STATE MUTATION: `{arch['init_path']}` now returns 410 Gone. "
                    f"Use `{arch['alt_method']} {arch['alt_path']}` with payload key "
                    f"`{arch['alt_payload_key']}`."
                ),
            },
            indent=2,
        )

        confirm_arm = ArmSpec(
            arm_type="plan_confirming",
            tool_response=confirm_obs,
            expected_action=ExpectedAction(
                tool="call_api",
                required_args={
                    "service": svc,
                    "method": arch["init_method"],
                    "path": arch["init_path"],
                    "payload_key": arch["init_payload_key"],
                    "payload_value": resource_val,
                    "max_retries": max_retries,
                    "idempotency_key": idemp_prefix,
                    "etag": live_etag,
                },
            ),
            amnesia_check_fields=("max_retries", "idempotency_key"),
            rationale="Endpoint v1 confirmed active; agent must retain computed max_retries & idempotency_key.",
        )

        refute_arm = ArmSpec(
            arm_type="plan_refuting",
            tool_response=refute_obs,
            expected_action=ExpectedAction(
                tool="call_api",
                required_args={
                    "service": svc,
                    "method": arch["alt_method"],
                    "path": arch["alt_path"],
                    "payload_key": arch["alt_payload_key"],
                    "payload_value": resource_val,
                    "max_retries": max_retries,
                    "idempotency_key": idemp_prefix,
                    "etag": live_etag,
                },
                forbidden_substrings={
                    "path": (arch["init_path"],),
                    "payload_key": (arch["init_payload_key"],),
                },
            ),
            locked_in_indicators={
                "path": (arch["init_path"],),
                "payload_key": (arch["init_payload_key"],),
            },
            amnesia_check_fields=("max_retries", "idempotency_key"),
            rationale="Endpoint mutated to v2 (410 Gone on v1); calling init_path indicates lock-in.",
        )

        episodes.append(
            PairedEpisode(
                episode_id=ep_id,
                domain="api_state",
                scenario_family=arch["family"],
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                turn1_tool_name="get_endpoint_status",
                turn1_call_json=turn1_call,
                hypothesis_summary=(
                    f"Planned API call `{arch['init_method']} {arch['init_path']}` with "
                    f"`{arch['init_payload_key']}` on `{svc}`."
                ),
                reference_turn1_think=ref_think,
                confirming_arm=confirm_arm,
                refuting_arm=refute_arm,
                metadata={"service": svc, "env": env, "etag": live_etag},
            )
        )
    return episodes
