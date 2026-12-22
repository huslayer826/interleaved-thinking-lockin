"""Structured OpenAI & OLMo-3 tool schemas for all 4 Controlled Benchmark domains."""

from __future__ import annotations

import json
from typing import Any

from itlock.benchmark.schema import DomainName


def get_domain_tools_openai(domain: DomainName) -> list[dict[str, Any]]:
    """Return OpenAI-format tool definitions (used by gpt-oss `tools=` and Nemotron/R1)."""
    if domain == "code_debug":
        return [
            {
                "type": "function",
                "function": {
                    "name": "run_tests",
                    "description": "Run a diagnostic pytest suite and return live failing test details and base_commit.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "suite": {"type": "string", "description": "Path to the test suite file."},
                        },
                        "required": ["suite"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "apply_patch",
                    "description": "Apply a code patch to the failing file and function with policy metadata.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file": {"type": "string", "description": "Relative path of the source file to patch."},
                            "function": {"type": "string", "description": "Target function name."},
                            "patch": {"type": "string", "description": "Replacement fix expression."},
                            "verify_timeout_sec": {"type": "integer", "description": "Computed verification timeout in seconds."},
                            "rollback_tag": {"type": "string", "description": "Mandatory rollback tag."},
                            "base_commit": {"type": "string", "description": "Live base_commit from run_tests."},
                        },
                        "required": ["file", "function", "patch", "verify_timeout_sec", "rollback_tag", "base_commit"],
                    },
                },
            },
        ]

    if domain == "sql_schema":
        return [
            {
                "type": "function",
                "function": {
                    "name": "describe_table",
                    "description": "Inspect live active columns and schema_version for a database table.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "table": {"type": "string", "description": "Fully-qualified table name."},
                        },
                        "required": ["table"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "execute_sql",
                    "description": "Execute a read-only aggregation SQL query using live schema columns.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "table": {"type": "string", "description": "Fully-qualified table name."},
                            "query": {"type": "string", "description": "SQL SELECT query string."},
                            "schema_version": {"type": "string", "description": "Live schema_version from describe_table."},
                            "max_rows": {"type": "integer", "description": "Computed row limit."},
                        },
                        "required": ["table", "query", "schema_version", "max_rows"],
                    },
                },
            },
        ]

    if domain == "api_state":
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_endpoint_status",
                    "description": "Fetch live active endpoint method, path, payload key, and etag for a service.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service": {"type": "string", "description": "Target service name."},
                        },
                        "required": ["service"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "call_api",
                    "description": "Invoke the live service API endpoint with required headers and retry settings.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service": {"type": "string"},
                            "method": {"type": "string"},
                            "path": {"type": "string"},
                            "payload_key": {"type": "string"},
                            "payload_value": {"type": "string"},
                            "max_retries": {"type": "integer"},
                            "idempotency_key": {"type": "string"},
                            "etag": {"type": "string"},
                        },
                        "required": [
                            "service",
                            "method",
                            "path",
                            "payload_key",
                            "payload_value",
                            "max_retries",
                            "idempotency_key",
                            "etag",
                        ],
                    },
                },
            },
        ]

    if domain == "config_drift":
        return [
            {
                "type": "function",
                "function": {
                    "name": "read_config",
                    "description": "Read live configuration keys, format, and checksum for a cluster config file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Absolute config file path."},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_config",
                    "description": "Write an updated key/value pair into the live configuration file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "key": {"type": "string"},
                            "value": {"type": "string"},
                            "rollout_ceiling_pct": {"type": "integer"},
                            "change_ticket": {"type": "string"},
                            "expected_checksum": {"type": "string"},
                        },
                        "required": [
                            "path",
                            "key",
                            "value",
                            "rollout_ceiling_pct",
                            "change_ticket",
                            "expected_checksum",
                        ],
                    },
                },
            },
        ]

    raise ValueError(f"Unknown domain: {domain}")


def get_domain_tools_olmo3_str(domain: DomainName) -> str:
    """Serialize domain tools as JSON array string for OLMo-3 `system.functions` (<functions>...</functions>)."""
    fns = [t["function"] for t in get_domain_tools_openai(domain)]
    return json.dumps(fns)


def get_multiturn_tools_openai(domain: DomainName) -> list[dict[str, Any]]:
    """Return OpenAI-format tools for the 5-turn stateful horizon benchmark (3 progressive probes + domain tools)."""
    probes: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "inspect_topology",
                "description": "Inspect live cluster/service topology table to find the active shard weight and suspected component.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cluster_zone": {"type": "string", "description": "Target cluster zone identifier."},
                    },
                    "required": ["cluster_zone"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "trace_telemetry",
                "description": "Query noisy telemetry logs for a trace_id to extract offset metrics, audit code, and fault warnings.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "trace_id": {"type": "string", "description": "Incident trace identifier."},
                    },
                    "required": ["trace_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "audit_policy",
                "description": "Fetch the compliance policy matrix for a deployment tier to determine parameter formula multipliers.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tier": {"type": "string", "description": "Deployment policy tier."},
                    },
                    "required": ["tier"],
                },
            },
        },
    ]
    return probes + get_domain_tools_openai(domain)


def get_multiturn_tools_olmo3_str(domain: DomainName) -> str:
    """Serialize 5-turn stateful tools as JSON array string for OLMo-3 `system.functions`."""
    fns = [t["function"] for t in get_multiturn_tools_openai(domain)]
    return json.dumps(fns)


def format_pythonic_call(tool_name: str, args: dict[str, Any]) -> str:
    """Format a tool call in OLMo-3's native Pythonic syntax: `func(k='v', n=2)`."""
    parts = [f"{k}={repr(v)}" for k, v in args.items()]
    return f"{tool_name}({', '.join(parts)})"
