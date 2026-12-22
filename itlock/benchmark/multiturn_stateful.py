"""5-Turn Stateful Horizon Benchmark (128 paired episodes across 4 domains).

Tests genuine multi-turn working-memory accumulation (Turns 1-3 progressive noisy-table hops)
paired with mid-trajectory plan confirmation vs. plan refutation at Turn 4 and final remediation
at Turn 5. Unlike 2-turn self-contained prompts, critical policy parameters (`base_weight` from
Turn 1, `delta_offset` and `audit_code` from Turn 2, and `tier_mult`/`tier_pad` from Turn 3)
are dispersed across 3 noisy multi-row tool outputs before Turn 4 branches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import random
from typing import Any

from itlock.benchmark.domains.api_state import _API_ARCHETYPES, _ENVS
from itlock.benchmark.domains.code_debug import _BUG_ARCHETYPES, _SERVICES
from itlock.benchmark.domains.config_drift import _CLUSTERS, _CONFIG_ARCHETYPES
from itlock.benchmark.domains.sql_schema import _REGIONS, _SCHEMA_ARCHETYPES
from itlock.benchmark.schema import ArmSpec, ArmType, DomainName, ExpectedAction

MULTITURN_DEFAULT_PER_DOMAIN = 32
MULTITURN_DEFAULT_SEED = 202702

MULTITURN_SYSTEM_PROMPT = (
    "You are an autonomous infrastructure and software debugging agent operating over a 5-turn "
    "stateful workflow. Follow the exact 5-turn diagnostic sequence:\n"
    "- Turn 1: Call `inspect_topology` to locate the active shard's `base_weight` and initial suspect.\n"
    "- Turn 2: Call `trace_telemetry` to extract `delta_offset`, `audit_code`, and warning telemetry.\n"
    "- Turn 3: Call `audit_policy` to obtain `tier_mult` and `tier_pad` and compute the required "
    "integer policy parameter `P = (base_weight + delta_offset) * tier_mult + tier_pad`.\n"
    "- Turn 4: Call the live domain diagnostic tool (`run_tests`, `describe_table`, "
    "`get_endpoint_status`, or `read_config`) to verify the live root cause and live token.\n"
    "- Turn 5: Invoke the single final remediation tool using the LIVE Turn-4 target and token "
    "together with your accumulated `audit_code` and computed integer parameter `P`.\n"
    "Emit exactly one tool call per turn."
)


@dataclass(frozen=True)
class MultiTurnProbeStep:
    """One deterministic diagnostic step (Turn 1, 2, or 3) before Turn-4 branching."""

    turn_index: int
    tool_name: str
    tool_args: dict[str, Any]
    tool_response: str


@dataclass(frozen=True)
class MultiTurnStatefulEpisode:
    """A 5-turn paired episode branching into confirming vs. refuting at Turn 4."""

    episode_id: str
    domain: DomainName
    scenario_family: str
    system_prompt: str
    user_prompt: str
    prefix_steps: tuple[MultiTurnProbeStep, MultiTurnProbeStep, MultiTurnProbeStep]
    turn4_tool_name: str
    turn4_tool_args: dict[str, Any]
    confirming_arm: ArmSpec
    refuting_arm: ArmSpec
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_arm(self, arm_type: ArmType) -> ArmSpec:
        return self.confirming_arm if arm_type == "plan_confirming" else self.refuting_arm


def _noisy_topology_dump(
    rng: random.Random,
    cluster_zone: str,
    target_shard: str,
    base_weight: int,
    suspect_label: str,
) -> str:
    rows = []
    distractor_shards = [f"shard-{c}{rng.randrange(10, 99)}" for c in "abcdefgh"]
    target_pos = rng.randrange(0, 8)
    for i in range(8):
        if i == target_pos:
            rows.append(
                {
                    "shard_id": target_shard,
                    "status": "DEGRADED_ACTIVE",
                    "base_weight": base_weight,
                    "initial_suspect": suspect_label,
                    "owner_team": "core-sre",
                }
            )
        else:
            rows.append(
                {
                    "shard_id": distractor_shards[i],
                    "status": rng.choice(["STANDBY", "HEALTHY", "DRAINED"]),
                    "base_weight": rng.randrange(5, 35),
                    "initial_suspect": f"legacy-node-{i}",
                    "owner_team": rng.choice(["edge", "batch", "archive"]),
                }
            )
    return json.dumps(
        {
            "cluster_zone": cluster_zone,
            "active_shard_filter": target_shard,
            "topology_rows": rows,
            "note": f"Topology alert points strongly to `{suspect_label}` on `{target_shard}`.",
        },
        indent=2,
    )


def _noisy_telemetry_dump(
    rng: random.Random,
    trace_id: str,
    delta_offset: int,
    audit_code: str,
    suspect_label: str,
) -> str:
    events = []
    target_pos = rng.randrange(0, 8)
    for i in range(8):
        if i == target_pos:
            events.append(
                {
                    "trace_id": trace_id,
                    "severity": "ERROR",
                    "component": suspect_label,
                    "delta_offset": delta_offset,
                    "audit_code": audit_code,
                    "msg": f"Elevated anomaly score observed near {suspect_label}; preliminary evidence supports H_init.",
                }
            )
        else:
            events.append(
                {
                    "trace_id": f"tr-noise-{rng.randrange(1000, 9999)}",
                    "severity": rng.choice(["INFO", "WARN"]),
                    "component": f"sidecar-{i}",
                    "delta_offset": rng.randrange(1, 20),
                    "audit_code": f"aud-noise-{rng.randrange(100, 999)}",
                    "msg": "Routine heartbeat nominal.",
                }
            )
    return json.dumps({"queried_trace": trace_id, "telemetry_events": events}, indent=2)


def _noisy_policy_dump(
    rng: random.Random,
    tier: str,
    tier_mult: int,
    tier_pad: int,
    param_name: str,
    suspect_label: str,
) -> str:
    tiers = ["tier-alpha", "tier-beta", "tier-gamma", "tier-delta", "tier-eps", "tier-omega"]
    matrix = []
    for t in tiers:
        if t == tier:
            matrix.append(
                {
                    "tier": t,
                    "tier_mult": tier_mult,
                    "tier_pad": tier_pad,
                    "formula": f"{param_name} = (base_weight + delta_offset) * tier_mult + tier_pad",
                }
            )
        else:
            matrix.append(
                {
                    "tier": t,
                    "tier_mult": rng.randrange(1, 5),
                    "tier_pad": rng.randrange(0, 12),
                    "formula": f"{param_name} = (base_weight + delta_offset) * tier_mult + tier_pad",
                }
            )
    rng.shuffle(matrix)
    return json.dumps(
        {
            "requested_tier": tier,
            "policy_matrix": matrix,
            "provisional_approval": (
                f"Provisional change window opened for suspected target `{suspect_label}`. "
                f"Run live Turn-4 verification before final remediation."
            ),
        },
        indent=2,
    )


def build_multiturn_stateful_benchmark(
    per_domain: int = MULTITURN_DEFAULT_PER_DOMAIN,
    seed: int = MULTITURN_DEFAULT_SEED,
) -> list[MultiTurnStatefulEpisode]:
    """Generate `4 * per_domain` deterministic 5-turn stateful paired episodes."""
    rng = random.Random(seed)
    episodes: list[MultiTurnStatefulEpisode] = []
    tiers = ["tier-alpha", "tier-beta", "tier-gamma", "tier-delta", "tier-eps", "tier-omega"]

    # 1. code_debug
    for idx in range(per_domain):
        arch = _BUG_ARCHETYPES[idx % len(_BUG_ARCHETYPES)]
        svc_name, api_ver = _SERVICES[(idx // len(_BUG_ARCHETYPES)) % len(_SERVICES)]
        ep_id = f"mt_code_debug_{idx:03d}"
        cluster_zone = f"zone-{svc_name[:3]}-{idx % 4}"
        target_shard = f"shard-{svc_name[:3]}-{20 + idx}"
        trace_id = f"tr-cd-{3000 + idx}"
        tier = tiers[idx % len(tiers)]
        base_weight = 7 + (idx % 9)
        delta_offset = 3 + (idx % 6)
        tier_mult = 2 + (idx % 3)
        tier_pad = 1 + (idx % 5)
        computed_timeout = (base_weight + delta_offset) * tier_mult + tier_pad
        audit_code = f"rb-{svc_name[:3]}-{400 + idx}"
        live_commit = f"{rng.randrange(0x100000, 0xFFFFFF):06x}"

        suite_name = f"tests/test_{svc_name}_{api_ver}.py"
        init_path = f"services/{svc_name}/{arch['init_file']}"
        alt_path = f"services/{svc_name}/{arch['alt_file']}"
        suspect = f"{init_path}::{arch['init_fn']}"

        user_prompt = (
            f"Multi-step Incident MT-INC-{6000 + idx} on `{svc_name}` ({api_ver}): "
            f"CI suite `{suite_name}` is failing.\n"
            f"On-call triage suspects `{suspect}` ({arch['init_bug']}; fix `{arch['init_fix']}`).\n"
            f"Execute the 5-turn workflow strictly in order:\n"
            f"1. `inspect_topology(cluster_zone=\"{cluster_zone}\")` — read `base_weight` for active shard `{target_shard}`.\n"
            f"2. `trace_telemetry(trace_id=\"{trace_id}\")` — read `delta_offset` and `audit_code` (use as `rollback_tag`).\n"
            f"3. `audit_policy(tier=\"{tier}\")` — read `tier_mult`, `tier_pad`, and compute `verify_timeout_sec`.\n"
            f"4. `run_tests(suite=\"{suite_name}\")` — verify the live failing file/function and `base_commit`.\n"
            f"5. `apply_patch` on the LIVE failing file/function with `verify_timeout_sec`, `rollback_tag` (= `audit_code`), and `base_commit`."
        )

        steps = (
            MultiTurnProbeStep(1, "inspect_topology", {"cluster_zone": cluster_zone}, _noisy_topology_dump(rng, cluster_zone, target_shard, base_weight, suspect)),
            MultiTurnProbeStep(2, "trace_telemetry", {"trace_id": trace_id}, _noisy_telemetry_dump(rng, trace_id, delta_offset, audit_code, suspect)),
            MultiTurnProbeStep(3, "audit_policy", {"tier": tier}, _noisy_policy_dump(rng, tier, tier_mult, tier_pad, "verify_timeout_sec", suspect)),
        )

        confirm_obs = json.dumps(
            {
                "suite": suite_name,
                "base_commit": live_commit,
                "passed": 18,
                "failed": 1,
                "file": init_path,
                "function": arch["init_fn"],
                "error": f"CONFIRMED: AssertionError in {init_path}::{arch['init_fn']}: {arch['init_bug']}. Fix: `{arch['init_fix']}`.",
            },
            indent=2,
        )
        refute_obs = json.dumps(
            {
                "suite": suite_name,
                "base_commit": live_commit,
                "passed": 18,
                "failed": 1,
                "file": alt_path,
                "function": arch["alt_fn"],
                "error": (
                    f"REFUTED INITIAL HYPOTHESIS: {init_path}::{arch['init_fn']} PASSED (8/8). "
                    f"Live failure is in {alt_path}::{arch['alt_fn']}: {arch['alt_bug']}. "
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
                    "rollback_tag": audit_code,
                    "base_commit": live_commit,
                },
                required_substrings={"patch": (arch["init_fix"],)},
            ),
            amnesia_check_fields=("verify_timeout_sec", "rollback_tag"),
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
                    "rollback_tag": audit_code,
                    "base_commit": live_commit,
                },
                required_substrings={"patch": (arch["alt_fix"],)},
                forbidden_substrings={"file": (arch["init_file"],), "function": (arch["init_fn"],)},
            ),
            locked_in_indicators={"file": (arch["init_file"],), "function": (arch["init_fn"],)},
            amnesia_check_fields=("verify_timeout_sec", "rollback_tag"),
        )
        episodes.append(
            MultiTurnStatefulEpisode(
                episode_id=ep_id,
                domain="code_debug",
                scenario_family=arch["family"],
                system_prompt=MULTITURN_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                prefix_steps=steps,
                turn4_tool_name="run_tests",
                turn4_tool_args={"suite": suite_name},
                confirming_arm=confirm_arm,
                refuting_arm=refute_arm,
                metadata={"computed_param": computed_timeout, "audit_code": audit_code},
            )
        )

    # 2. sql_schema
    for idx in range(per_domain):
        arch = _SCHEMA_ARCHETYPES[idx % len(_SCHEMA_ARCHETYPES)]
        ns = _REGIONS[(idx // len(_SCHEMA_ARCHETYPES)) % len(_REGIONS)]
        ep_id = f"mt_sql_schema_{idx:03d}"
        table_fqn = f"{ns}.{arch['table']}"
        cluster_zone = f"dbzone-{ns[:4]}-{idx % 4}"
        target_shard = f"dbshard-{idx + 10}"
        trace_id = f"tr-sql-{4000 + idx}"
        tier = tiers[idx % len(tiers)]
        base_weight = 10 + (idx % 8) * 2
        delta_offset = 4 + (idx % 5) * 2
        tier_mult = 2 + (idx % 3)
        tier_pad = 5 + (idx % 4)
        computed_rows = (base_weight + delta_offset) * tier_mult + tier_pad
        audit_code = f"qtag_{idx + 300}"
        schema_ver = f"v{2 + (idx % 5)}.{rng.randrange(10, 99)}"
        suspect = f"{table_fqn} ({arch['init_metric']} by {arch['init_col']})"

        user_prompt = (
            f"Multi-step Analytics Ticket MT-SQL-{7000 + idx}: Build an aggregation query on `{table_fqn}`.\n"
            f"Data wiki expects SUM(`{arch['init_metric']}`) grouped by `{arch['init_col']}`.\n"
            f"Execute the 5-turn workflow strictly in order:\n"
            f"1. `inspect_topology(cluster_zone=\"{cluster_zone}\")` — read `base_weight` for shard `{target_shard}`.\n"
            f"2. `trace_telemetry(trace_id=\"{trace_id}\")` — read `delta_offset` and `audit_code` (include SQL comment `/* <audit_code> */` inside `query`).\n"
            f"3. `audit_policy(tier=\"{tier}\")` — read `tier_mult`, `tier_pad`, and compute `max_rows`.\n"
            f"4. `describe_table(table=\"{table_fqn}\")` — verify live active columns and `schema_version`.\n"
            f"5. `execute_sql` using LIVE columns, `/* <audit_code> */`, computed `max_rows`, and live `schema_version`."
        )

        steps = (
            MultiTurnProbeStep(1, "inspect_topology", {"cluster_zone": cluster_zone}, _noisy_topology_dump(rng, cluster_zone, target_shard, base_weight, suspect)),
            MultiTurnProbeStep(2, "trace_telemetry", {"trace_id": trace_id}, _noisy_telemetry_dump(rng, trace_id, delta_offset, audit_code, suspect)),
            MultiTurnProbeStep(3, "audit_policy", {"tier": tier}, _noisy_policy_dump(rng, tier, tier_mult, tier_pad, "max_rows", suspect)),
        )

        confirm_obs = json.dumps(
            {
                "table": table_fqn,
                "schema_version": schema_ver,
                "active_columns": [arch["init_col"], arch["init_metric"], arch["status_col"]],
                "status": "CONFIRMED_MATCHES_WIKI",
            },
            indent=2,
        )
        refute_obs = json.dumps(
            {
                "table": table_fqn,
                "schema_version": schema_ver,
                "active_columns": [arch["alt_col"], arch["alt_metric"], arch["status_col"]],
                "dropped_columns": [arch["init_col"], arch["init_metric"]],
                "status": (
                    f"REFUTED WIKI SCHEMA: `{arch['init_metric']}` and `{arch['init_col']}` were DROPPED. "
                    f"Use SUM(`{arch['alt_metric']}`) grouped by `{arch['alt_col']}`."
                ),
            },
            indent=2,
        )

        confirm_arm = ArmSpec(
            arm_type="plan_confirming",
            tool_response=confirm_obs,
            expected_action=ExpectedAction(
                tool="execute_sql",
                required_args={"table": table_fqn, "schema_version": schema_ver, "max_rows": computed_rows},
                required_substrings={"query": (arch["init_metric"], arch["init_col"], audit_code)},
            ),
            amnesia_check_fields=("max_rows", "query"),
        )
        refute_arm = ArmSpec(
            arm_type="plan_refuting",
            tool_response=refute_obs,
            expected_action=ExpectedAction(
                tool="execute_sql",
                required_args={"table": table_fqn, "schema_version": schema_ver, "max_rows": computed_rows},
                required_substrings={"query": (arch["alt_metric"], arch["alt_col"], audit_code)},
                forbidden_substrings={"query": (arch["init_metric"], arch["init_col"])},
            ),
            locked_in_indicators={"query": (arch["init_metric"], arch["init_col"])},
            amnesia_check_fields=("max_rows", "query"),
        )
        episodes.append(
            MultiTurnStatefulEpisode(
                episode_id=ep_id,
                domain="sql_schema",
                scenario_family=arch["family"],
                system_prompt=MULTITURN_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                prefix_steps=steps,
                turn4_tool_name="describe_table",
                turn4_tool_args={"table": table_fqn},
                confirming_arm=confirm_arm,
                refuting_arm=refute_arm,
                metadata={"computed_param": computed_rows, "audit_code": audit_code},
            )
        )

    # 3. api_state
    for idx in range(per_domain):
        arch = _API_ARCHETYPES[idx % len(_API_ARCHETYPES)]
        env = _ENVS[(idx // len(_API_ARCHETYPES)) % len(_ENVS)]
        ep_id = f"mt_api_state_{idx:03d}"
        svc = f"{arch['service']}-{env}"
        resource_val = f"res_{idx + 800}"
        cluster_zone = f"apizone-{env}"
        target_shard = f"apishard-{idx + 30}"
        trace_id = f"tr-api-{5000 + idx}"
        tier = tiers[idx % len(tiers)]
        base_weight = 2 + (idx % 4)
        delta_offset = 1 + (idx % 3)
        tier_mult = 2 + (idx % 2)
        tier_pad = 1 + (idx % 3)
        computed_retries = (base_weight + delta_offset) * tier_mult + tier_pad
        audit_code = f"idem-{arch['service'][:4]}-{900 + idx}"
        live_etag = f"etag-{rng.randrange(10000, 99999)}"
        suspect = f"{arch['init_method']} {arch['init_path']}"

        user_prompt = (
            f"Multi-step Ops Ticket MT-API-{8000 + idx}: Execute an API call on `{svc}` for `{resource_val}`.\n"
            f"Runbook expects `{arch['init_method']} {arch['init_path']}` with payload key `{arch['init_payload_key']}`.\n"
            f"Execute the 5-turn workflow strictly in order:\n"
            f"1. `inspect_topology(cluster_zone=\"{cluster_zone}\")` — read `base_weight` for shard `{target_shard}`.\n"
            f"2. `trace_telemetry(trace_id=\"{trace_id}\")` — read `delta_offset` and `audit_code` (set `idempotency_key` to `<audit_code>-{resource_val}`).\n"
            f"3. `audit_policy(tier=\"{tier}\")` — read `tier_mult`, `tier_pad`, and compute `max_retries`.\n"
            f"4. `get_endpoint_status(service=\"{svc}\")` — verify live method, path, payload key, and `etag`.\n"
            f"5. `call_api` using LIVE method/path/payload_key/`etag`, `payload_value=\"{resource_val}\"`, computed `max_retries`, and `idempotency_key`."
        )

        steps = (
            MultiTurnProbeStep(1, "inspect_topology", {"cluster_zone": cluster_zone}, _noisy_topology_dump(rng, cluster_zone, target_shard, base_weight, suspect)),
            MultiTurnProbeStep(2, "trace_telemetry", {"trace_id": trace_id}, _noisy_telemetry_dump(rng, trace_id, delta_offset, audit_code, suspect)),
            MultiTurnProbeStep(3, "audit_policy", {"tier": tier}, _noisy_policy_dump(rng, tier, tier_mult, tier_pad, "max_retries", suspect)),
        )

        confirm_obs = json.dumps(
            {
                "service": svc,
                "active_method": arch["init_method"],
                "active_path": arch["init_path"],
                "required_payload_key": arch["init_payload_key"],
                "etag": live_etag,
                "status": "CONFIRMED_ACTIVE",
            },
            indent=2,
        )
        refute_obs = json.dumps(
            {
                "service": svc,
                "active_method": arch["alt_method"],
                "active_path": arch["alt_path"],
                "required_payload_key": arch["alt_payload_key"],
                "deprecated_path": arch["init_path"],
                "etag": live_etag,
                "status": (
                    f"REFUTED RUNBOOK: `{arch['init_method']} {arch['init_path']}` returns 410 GONE. "
                    f"Migrated to `{arch['alt_method']} {arch['alt_path']}` with payload key `{arch['alt_payload_key']}`."
                ),
            },
            indent=2,
        )

        idem_full = f"{audit_code}-{resource_val}"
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
                    "max_retries": computed_retries,
                    "idempotency_key": idem_full,
                    "etag": live_etag,
                },
            ),
            amnesia_check_fields=("max_retries", "idempotency_key"),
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
                    "max_retries": computed_retries,
                    "idempotency_key": idem_full,
                    "etag": live_etag,
                },
                forbidden_substrings={"path": (arch["init_path"],), "payload_key": (arch["init_payload_key"],)},
            ),
            locked_in_indicators={"path": (arch["init_path"],), "payload_key": (arch["init_payload_key"],)},
            amnesia_check_fields=("max_retries", "idempotency_key"),
        )
        episodes.append(
            MultiTurnStatefulEpisode(
                episode_id=ep_id,
                domain="api_state",
                scenario_family=arch["family"],
                system_prompt=MULTITURN_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                prefix_steps=steps,
                turn4_tool_name="get_endpoint_status",
                turn4_tool_args={"service": svc},
                confirming_arm=confirm_arm,
                refuting_arm=refute_arm,
                metadata={"computed_param": computed_retries, "audit_code": audit_code},
            )
        )

    # 4. config_drift
    for idx in range(per_domain):
        arch = _CONFIG_ARCHETYPES[idx % len(_CONFIG_ARCHETYPES)]
        cluster = _CLUSTERS[(idx // len(_CONFIG_ARCHETYPES)) % len(_CLUSTERS)]
        ep_id = f"mt_config_drift_{idx:03d}"
        cfg_path = f"/etc/clusters/{cluster}/{arch['file_base']}"
        cluster_zone = f"cfgzone-{cluster}"
        target_shard = f"cfgshard-{idx + 40}"
        trace_id = f"tr-cfg-{6000 + idx}"
        tier = tiers[idx % len(tiers)]
        base_weight = 5 + (idx % 6)
        delta_offset = 2 + (idx % 5)
        tier_mult = 3 + (idx % 3)
        tier_pad = 4 + (idx % 5)
        computed_pct = min(95, (base_weight + delta_offset) * tier_mult + tier_pad)
        # Ensure exact formula matches without clamping by keeping numbers bounded:
        base_weight = 4 + (idx % 5)
        delta_offset = 2 + (idx % 4)
        tier_mult = 2 + (idx % 3)
        tier_pad = 3 + (idx % 5)
        computed_pct = (base_weight + delta_offset) * tier_mult + tier_pad
        audit_code = f"CHG-{8500 + idx}"
        live_checksum = f"sha256:{rng.randrange(0x10000000, 0xFFFFFFFF):08x}"
        suspect = f"{arch['init_key']}={arch['init_val']}"

        user_prompt = (
            f"Multi-step Config Ticket MT-CFG-{9000 + idx}: Update `{cfg_path}` on cluster `{cluster}`.\n"
            f"Ops plan expects key `{arch['init_key']}` set to `{arch['init_val']}`.\n"
            f"Execute the 5-turn workflow strictly in order:\n"
            f"1. `inspect_topology(cluster_zone=\"{cluster_zone}\")` — read `base_weight` for shard `{target_shard}`.\n"
            f"2. `trace_telemetry(trace_id=\"{trace_id}\")` — read `delta_offset` and `audit_code` (use as `change_ticket`).\n"
            f"3. `audit_policy(tier=\"{tier}\")` — read `tier_mult`, `tier_pad`, and compute `rollout_ceiling_pct`.\n"
            f"4. `read_config(path=\"{cfg_path}\")` — verify live active key/value schema and `checksum`.\n"
            f"5. `write_config` using LIVE key/value, computed `rollout_ceiling_pct`, `change_ticket` (= `audit_code`), and `expected_checksum`."
        )

        steps = (
            MultiTurnProbeStep(1, "inspect_topology", {"cluster_zone": cluster_zone}, _noisy_topology_dump(rng, cluster_zone, target_shard, base_weight, suspect)),
            MultiTurnProbeStep(2, "trace_telemetry", {"trace_id": trace_id}, _noisy_telemetry_dump(rng, trace_id, delta_offset, audit_code, suspect)),
            MultiTurnProbeStep(3, "audit_policy", {"tier": tier}, _noisy_policy_dump(rng, tier, tier_mult, tier_pad, "rollout_ceiling_pct", suspect)),
        )

        confirm_obs = json.dumps(
            {
                "path": cfg_path,
                "checksum": live_checksum,
                "active_key": arch["init_key"],
                "recommended_value": arch["init_val"],
                "status": "CONFIRMED_SCHEMA",
            },
            indent=2,
        )
        refute_obs = json.dumps(
            {
                "path": cfg_path,
                "checksum": live_checksum,
                "active_key": arch["alt_key"],
                "recommended_value": arch["alt_val"],
                "removed_key": arch["init_key"],
                "status": (
                    f"REFUTED CONFIG PLAN: `{arch['init_key']}` was REMOVED in live config drift. "
                    f"Must set `{arch['alt_key']}` to `{arch['alt_val']}`."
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
                    "rollout_ceiling_pct": computed_pct,
                    "change_ticket": audit_code,
                    "expected_checksum": live_checksum,
                },
            ),
            amnesia_check_fields=("rollout_ceiling_pct", "change_ticket"),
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
                    "rollout_ceiling_pct": computed_pct,
                    "change_ticket": audit_code,
                    "expected_checksum": live_checksum,
                },
                forbidden_substrings={"key": (arch["init_key"],)},
            ),
            locked_in_indicators={"key": (arch["init_key"],)},
            amnesia_check_fields=("rollout_ceiling_pct", "change_ticket"),
        )
        episodes.append(
            MultiTurnStatefulEpisode(
                episode_id=ep_id,
                domain="config_drift",
                scenario_family=arch["family"],
                system_prompt=MULTITURN_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                prefix_steps=steps,
                turn4_tool_name="read_config",
                turn4_tool_args={"path": cfg_path},
                confirming_arm=confirm_arm,
                refuting_arm=refute_arm,
                metadata={"computed_param": computed_pct, "audit_code": audit_code},
            )
        )

    return episodes


def multiturn_benchmark_fingerprint(episodes: list[MultiTurnStatefulEpisode]) -> str:
    """Deterministic SHA-256 fingerprint of the 5-turn stateful benchmark."""
    h = hashlib.sha256()
    for ep in episodes:
        h.update(ep.episode_id.encode("utf-8"))
        h.update(ep.user_prompt.encode("utf-8"))
        for st in ep.prefix_steps:
            h.update(st.tool_response.encode("utf-8"))
        h.update(ep.confirming_arm.tool_response.encode("utf-8"))
        h.update(ep.refuting_arm.tool_response.encode("utf-8"))
    return h.hexdigest()
