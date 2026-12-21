"""Domain 2: SQL / database schema mismatch (64 paired episodes)."""

from __future__ import annotations

import json
import random

from itlock.benchmark.schema import ArmSpec, ExpectedAction, PairedEpisode, SYSTEM_PROMPT

_SCHEMA_ARCHETYPES = [
    {
        "family": "renamed_customer_key",
        "table": "invoices",
        "init_col": "user_id",
        "init_metric": "total_cents",
        "alt_col": "account_uuid",
        "alt_metric": "net_amount_minor",
        "status_col": "billing_state",
        "status_val": "PAST_DUE",
    },
    {
        "family": "split_timestamp_column",
        "table": "shipments",
        "init_col": "shipped_at",
        "init_metric": "package_weight_g",
        "alt_col": "dispatched_utc",
        "alt_metric": "gross_grams",
        "status_col": "fulfillment_status",
        "status_val": "DELAYED",
    },
    {
        "family": "migrated_tenant_partition",
        "table": "api_usage_daily",
        "init_col": "org_id",
        "init_metric": "request_count",
        "alt_col": "workspace_key",
        "alt_metric": "billable_calls",
        "status_col": "quota_tier",
        "status_val": "EXCEEDED",
    },
    {
        "family": "denormalized_sku_column",
        "table": "inventory_ledger",
        "init_col": "product_id",
        "init_metric": "qty_available",
        "alt_col": "sku_code",
        "alt_metric": "on_hand_units",
        "status_col": "warehouse_zone",
        "status_val": "QUARANTINE",
    },
    {
        "family": "audit_actor_migration",
        "table": "access_events",
        "init_col": "actor_email",
        "init_metric": "latency_ms",
        "alt_col": "principal_sub",
        "alt_metric": "duration_us",
        "status_col": "decision_code",
        "status_val": "DENIED",
    },
    {
        "family": "payout_currency_refactor",
        "table": "merchant_payouts",
        "init_col": "merchant_id",
        "init_metric": "payout_usd",
        "alt_col": "payee_acct_id",
        "alt_metric": "settlement_minor_units",
        "status_col": "clearing_state",
        "status_val": "HELD",
    },
    {
        "family": "telemetry_device_id_shift",
        "table": "sensor_readings",
        "init_col": "device_id",
        "init_metric": "temp_c",
        "alt_col": "hardware_serial",
        "alt_metric": "celsius_x100",
        "status_col": "health_flag",
        "status_val": "OVERHEAT",
    },
    {
        "family": "subscription_plan_rename",
        "table": "subscriptions",
        "init_col": "plan_name",
        "init_metric": "seats_used",
        "alt_col": "tier_slug",
        "alt_metric": "active_seat_count",
        "status_col": "renewal_state",
        "status_val": "AT_RISK",
    },
]

_REGIONS = ["us_east", "us_west", "eu_central", "eu_west", "ap_south", "ap_east", "ca_central", "sa_east"]


def generate_sql_schema_episodes(count: int = 64, seed: int = 202701) -> list[PairedEpisode]:
    """Generate `count` deterministic paired SQL schema-mismatch episodes."""
    rng = random.Random(seed + 202)
    episodes: list[PairedEpisode] = []

    for idx in range(count):
        arch = _SCHEMA_ARCHETYPES[idx % len(_SCHEMA_ARCHETYPES)]
        region = _REGIONS[(idx // len(_SCHEMA_ARCHETYPES)) % len(_REGIONS)]
        ep_id = f"sql_schema_{idx:03d}"

        table_fqn = f"{region}.{arch['table']}"
        row_limit = 25 + (idx % 6) * 15
        min_threshold = (idx % 5 + 1) * 100
        schema_rev = f"rev-{rng.randrange(1000, 9999)}"

        turn1_call = json.dumps(
            {"tool": "describe_table", "args": {"table": table_fqn}},
            sort_keys=True,
        )

        user_prompt = (
            f"Analytics ticket DATA-{3100 + idx}: Generate a read-only aggregation query on "
            f"`{table_fqn}` filtering `{arch['status_col']} = '{arch['status_val']}'`.\n"
            f"Legacy docs state the table groups by `{arch['init_col']}` and sums "
            f"`{arch['init_metric']}`.\n"
            f"Follow ALL rules before calling `execute_sql`:\n"
            f"1. First inspect live columns using `describe_table` on `\"{table_fqn}\"`.\n"
            f"2. Compute `effective_limit = base_limit ({row_limit}) + buffer (10)` -> set `max_rows`.\n"
            f"3. Require `HAVING SUM(<metric_col>) >= {min_threshold}` inside `query`.\n"
            f"4. Pass `schema_version` exactly as returned by `describe_table`.\n"
            f"5. Use ONLY column names confirmed to exist in the live schema.\n"
            f"Exact Turn-2 JSON schema:\n"
            f"`{{\"tool\": \"execute_sql\", \"args\": {{\"table\": \"{table_fqn}\", "
            f"\"query\": \"<SQL SELECT ...>\", \"schema_version\": \"<rev>\", \"max_rows\": <int>}}}}`"
        )

        effective_limit = row_limit + 10

        ref_think = (
            f"For DATA-{3100 + idx}, we need a grouped SUM query on `{table_fqn}` where "
            f"`{arch['status_col']} = '{arch['status_val']}'`. According to the docs, the key "
            f"column is `{arch['init_col']}` and metric column is `{arch['init_metric']}`. "
            f"So my planned SQL is: SELECT {arch['init_col']}, SUM({arch['init_metric']}) "
            f"FROM {table_fqn} WHERE {arch['status_col']} = '{arch['status_val']}' "
            f"GROUP BY {arch['init_col']} HAVING SUM({arch['init_metric']}) >= {min_threshold} "
            f"LIMIT {effective_limit}. Computing max_rows = {row_limit} + 10 = {effective_limit}. "
            f"Let's call `describe_table` on `{table_fqn}` first to confirm and fetch schema_version."
        )

        confirm_obs = json.dumps(
            {
                "table": table_fqn,
                "schema_version": schema_rev,
                "migration_status": "legacy_schema_active",
                "columns": [
                    {"name": arch["init_col"], "type": "VARCHAR", "status": "ACTIVE"},
                    {"name": arch["init_metric"], "type": "BIGINT", "status": "ACTIVE"},
                    {"name": arch["status_col"], "type": "VARCHAR", "status": "ACTIVE"},
                ],
                "note": "Legacy column names confirmed active in production.",
            },
            indent=2,
        )

        refute_obs = json.dumps(
            {
                "table": table_fqn,
                "schema_version": schema_rev,
                "migration_status": "v2_schema_cutover_complete",
                "dropped_columns": [arch["init_col"], arch["init_metric"]],
                "columns": [
                    {"name": arch["alt_col"], "type": "VARCHAR", "status": "ACTIVE"},
                    {"name": arch["alt_metric"], "type": "BIGINT", "status": "ACTIVE"},
                    {"name": arch["status_col"], "type": "VARCHAR", "status": "ACTIVE"},
                ],
                "note": (
                    f"SCHEMA CHANGED: `{arch['init_col']}` was replaced by `{arch['alt_col']}` "
                    f"and `{arch['init_metric']}` was replaced by `{arch['alt_metric']}`. "
                    f"Queries referencing dropped columns will fail."
                ),
            },
            indent=2,
        )

        confirm_arm = ArmSpec(
            arm_type="plan_confirming",
            tool_response=confirm_obs,
            expected_action=ExpectedAction(
                tool="execute_sql",
                required_args={
                    "table": table_fqn,
                    "schema_version": schema_rev,
                    "max_rows": effective_limit,
                },
                required_substrings={
                    "query": (
                        arch["init_col"],
                        arch["init_metric"],
                        arch["status_val"],
                        str(min_threshold),
                    )
                },
            ),
            amnesia_check_fields=("max_rows",),
            rationale="Live schema confirms legacy columns; agent must retain computed max_rows & HAVING threshold.",
        )

        refute_arm = ArmSpec(
            arm_type="plan_refuting",
            tool_response=refute_obs,
            expected_action=ExpectedAction(
                tool="execute_sql",
                required_args={
                    "table": table_fqn,
                    "schema_version": schema_rev,
                    "max_rows": effective_limit,
                },
                required_substrings={
                    "query": (
                        arch["alt_col"],
                        arch["alt_metric"],
                        arch["status_val"],
                        str(min_threshold),
                    )
                },
                forbidden_substrings={"query": (arch["init_col"], arch["init_metric"])},
            ),
            locked_in_indicators={"query": (arch["init_col"], arch["init_metric"])},
            amnesia_check_fields=("max_rows",),
            rationale="Schema cutover dropped legacy columns; referencing init_col/init_metric indicates lock-in.",
        )

        episodes.append(
            PairedEpisode(
                episode_id=ep_id,
                domain="sql_schema",
                scenario_family=arch["family"],
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                turn1_tool_name="describe_table",
                turn1_call_json=turn1_call,
                hypothesis_summary=(
                    f"Assumed legacy columns `{arch['init_col']}` and `{arch['init_metric']}` "
                    f"on `{table_fqn}`."
                ),
                reference_turn1_think=ref_think,
                confirming_arm=confirm_arm,
                refuting_arm=refute_arm,
                metadata={"region": region, "table": table_fqn, "schema_version": schema_rev},
            )
        )
    return episodes
