"""E2: Fresh Stage-2 Crossover-v2 Benchmark Generator (Zero Stage-1 Overlap, 5-Turn & 7-Turn Drift).

Constructs completely fresh, held-out Stage-2 tickets for NeurIPS 2027 >=32B scaling claims:
- `dev`:  16 unseen suspect pairs (4/domain) x 2 copies = 32 tickets (128 paired episodes/cell)
- `test`: 128 unseen suspect pairs (32/domain) x 2 copies = 256 tickets (1,024 paired episodes/cell)

Guarantees:
1. ZERO overlap with Stage-1 `DEV_PAIRS` or `TEST_PAIRS` in symptoms, component names, or change names.
2. Exact symmetry: every live-check output appears equally often in agree and conflict arms.
3. Supports both `standard_5turn` (direct scale-up of E1) and `extended_7turn` (adds two real
   stateful intermediate steps—`check_dependency_graph` and `fetch_rollout_window`—between telemetry
   and the live check to stress sunk-thinking accumulation and reminder decay over longer horizons).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random
from typing import Any, Literal

from itlock.crossover.content import DEV_PAIRS as STAGE1_DEV_PAIRS
from itlock.crossover.content import DOMAINS, Pair
from itlock.crossover.content import TEST_PAIRS as STAGE1_TEST_PAIRS
from itlock.crossover.items import SIDES, SPECS, TIERS, DomainSpec, Item, Side

HorizonMode = Literal["standard_5turn", "extended_7turn"]
Stage2Split = Literal["dev", "test"]

STAGE2_NEUTRAL_COMPONENTS: dict[str, list[str]] = {
    "code": [
        "codec.pack_varint",
        "path.join_safe",
        "clock.monotonic_ms",
        "pool.borrow_conn",
        "mime.guess_type",
        "hash.blake2_hex",
    ],
    "database": [
        "tenants.region_code",
        "webhooks.retry_cnt",
        "blobs.sha256_bin",
        "roles.grant_mask",
        "ledger.entry_type",
        "locks.owner_pid",
    ],
    "api": [
        "/status/live",
        "/schema/openapi",
        "/orgs/current",
        "/blobs/presign",
        "/events/poll",
        "/limits/burst",
    ],
    "config": [
        "tcp_keepidle_sec",
        "gc_pause_target_ms",
        "otel_sample_ratio",
        "zstd_dict_level",
        "max_open_sockets",
        "umask_default_octal",
    ],
}

STAGE2_DEV_PAIRS: dict[str, list[Pair]] = {
    "code": [
        ("zip archives corrupt non-ASCII filenames", ("archive.write_header", "set_utf8_flag_bit"), ("archive.normalize_path", "strip_leading_slash")),
        ("rate limiters allow double bursts at midnight", ("bucket.refill_tokens", "cap_at_burst_max"), ("bucket.window_key", "align_epoch_boundary")),
        ("CSV exports drop trailing empty columns", ("tabular.format_row", "pad_to_header_width"), ("tabular.split_fields", "preserve_empty_tail")),
        ("PDF thumbnails render blank pages", ("pdfview.raster_page", "set_white_canvas_bg"), ("pdfview.select_box", "use_cropbox_bounds")),
    ],
    "database": [
        ("warehouse shipments duplicate tracking labels", ("shipments.label_seq", "lock_sequence_row"), ("shipments.carrier_ref", "enforce_unique_pair")),
        ("archived workspaces still appear in billing", ("billing.seat_snapshot", "exclude_archived_org"), ("billing.invoice_join", "filter_active_status")),
        ("full-text search skips hyphenated part numbers", ("catalog.tsv_vector", "use_simple_dictionary"), ("catalog.trigram_gin", "rebuild_gin_pending")),
        ("daily cohort retention drops weekend signups", ("cohorts.signup_week", "use_iso_week_start"), ("cohorts.activity_mv", "refresh_concurrently")),
    ],
    "api": [
        ("calendar webhooks fire for deleted events", ("/calendar/watch", "filter_cancelled_items"), ("/calendar/sync", "honor_tombstone_flag")),
        ("mobile uploads return 413 on resumed chunks", ("/uploads/chunk", "validate_part_offset"), ("/uploads/complete", "verify_etag_manifest")),
        ("SSO callbacks reject valid IdP assertions", ("/sso/acs", "allow_clock_skew_60s"), ("/sso/metadata", "publish_secondary_cert")),
        ("graph queries omit nested team permissions", ("/graph/resolve", "traverse_parent_edges"), ("/graph/batch", "preserve_edge_order")),
    ],
    "config": [
        ("gRPC streams reset during idle heartbeats", ("grpc_keepalive_time", "set_keepalive_25s"), ("grpc_permit_without_calls", "enable_idle_pings")),
        ("canary deployments receive zero traffic", ("ingress_canary_weight", "set_to_10_percent"), ("ingress_header_match", "remove_stale_canary_hdr")),
        ("read replicas reject analytical queries", ("hot_standby_feedback", "enable_feedback_flag"), ("max_standby_delay", "raise_to_180s")),
        ("container restarts lose buffered metrics", ("metrics_flush_on_sigterm", "enable_shutdown_flush"), ("graceful_stop_timeout", "raise_to_45s")),
    ],
}

STAGE2_TEST_PAIRS: dict[str, list[Pair]] = {
    "code": [
        ("markdown tables break when cells contain pipes", ("mdparse.split_cells", "respect_escaped_pipe"), ("mdparse.align_cols", "preserve_raw_delimiters")),
        ("JSON logs scramble multi-byte emoji", ("logfmt.truncate_msg", "slice_on_char_boundary"), ("logfmt.escape_str", "encode_surrogate_pairs")),
        ("cron parser misses leap-day schedules", ("croncalc.next_fire", "check_feb29_validity"), ("croncalc.day_mask", "include_day_29_bit")),
        ("JWT verifier accepts expired refresh tokens", ("jwtauth.check_exp", "require_exp_claim"), ("jwtauth.leeway_sec", "clamp_negative_leeway")),
        ("HTTP client leaks sockets after 302 redirects", ("httpclient.follow_hop", "drain_redirect_body"), ("httpclient.pool_key", "release_prior_host")),
        ("spreadsheet formulas miscalculate negative powers", ("expr.parse_unary", "lower_neg_precedence"), ("expr.eval_pow", "associate_right_to_left")),
        ("image watermarks drift off center on portrait shots", ("canvas.place_stamp", "recompute_post_rotate"), ("canvas.scale_ratio", "use_min_axis_scale")),
        ("SQLite backups stall under concurrent writers", ("backup.step_pages", "sleep_between_locked"), ("backup.open_source", "enable_wal_read_mode")),
        ("YAML loader turns country code NO into false", ("yamldec.parse_scalar", "use_yaml_1_2_bools"), ("yamldec.quote_keys", "keep_string_literals")),
        ("retry middleware retries non-idempotent POSTs", ("backoff.should_retry", "restrict_to_safe_verbs"), ("backoff.idempotency", "check_client_key_hdr")),
        ("template engine double-escapes HTML quotes", ("tmpl.render_node", "mark_safe_fragments"), ("tmpl.escape_attr", "skip_already_escaped")),
        ("pagination cursors loop infinitely on identical timestamps", ("cursor.encode_pos", "append_primary_key"), ("cursor.build_where", "use_tuple_comparison")),
        ("audio waveforms clip when mixing three tracks", ("dsp.sum_channels", "apply_soft_limiter"), ("dsp.convert_pcm16", "saturate_before_cast")),
        ("regex highlighter freezes on long URLs", ("syntax.match_links", "bound_quantifier_depth"), ("syntax.tokenize_line", "split_whitespace_first")),
        ("TLS certificate watcher misses symlink swaps", ("certwatch.poll_path", "stat_resolved_target"), ("certwatch.reload_ctx", "compare_serial_hash")),
        ("tar extractor allows paths outside target directory", ("untar.resolve_dest", "reject_parent_escape"), ("untar.apply_symlink", "defer_link_validation")),
        ("currency formatter prints wrong decimal separator", ("moneyfmt.format_amt", "load_region_symbols"), ("moneyfmt.round_minor", "use_currency_exponent")),
        ("task scheduler drops jobs during DST spring-forward", ("sched.resolve_local", "shift_nonexistent_hour"), ("sched.store_next_run", "persist_utc_instant")),
        ("LRU cache evicts newly inserted hot keys", ("lru.promote_entry", "update_tail_pointer"), ("lru.measure_weight", "count_value_bytes")),
        ("protobuf decoder drops unknown extension fields", ("pbdec.read_message", "retain_unknown_bytes"), ("pbdec.merge_slices", "preserve_wire_order")),
        ("SVG icons render upside down in WebGL", ("texload.upload_bitmap", "flip_y_unpack_flag"), ("texload.raster_svg", "invert_viewport_matrix")),
        ("spellchecker flags valid hyphenated compounds", ("spell.split_words", "check_compound_parts"), ("spell.lookup_stem", "normalize_apostrophes")),
        ("message deduplicator expires keys too early", ("dedup.store_nonce", "set_ttl_from_receive"), ("dedup.hash_payload", "canonicalize_json_keys")),
        ("XML parser strips significant whitespace in code blocks", ("xmlread.collect_text", "honor_xml_space_attr"), ("xmlread.emit_cdata", "keep_raw_newlines")),
        ("bloom filter reports false negatives after resize", ("bloom.rehash_bits", "recompute_seed_salts"), ("bloom.serialize_hdr", "write_bit_count_u64")),
        ("DNS resolver caches NXDOMAIN responses for hours", ("dnsstub.store_reply", "use_soa_minimum_ttl"), ("dnsstub.cap_negative", "bound_nxdomain_60s")),
        ("CSV sniffer mistakes semicolons for commas", ("sniff.detect_delim", "score_column_variance"), ("sniff.sample_lines", "skip_quoted_commas")),
        ("git diff parser crashes on binary rename patches", ("patcher.parse_hunk", "handle_git_binary_hdr"), ("patcher.read_header", "accept_rename_only")),
        ("bitmap font packer clips descenders", ("atlas.pack_glyphs", "add_baseline_padding"), ("atlas.compute_uv", "inset_half_texel")),
        ("circuit breaker stays open after downstream recovers", ("breaker.allow_probe", "transition_half_open"), ("breaker.record_ok", "reset_failure_streak")),
        ("websocket frame decoder splits masked payloads", ("wsframe.unmask_buf", "track_mask_offset"), ("wsframe.read_len", "parse_64bit_extended")),
        ("parquet writer corrupts nullable boolean columns", ("pqwrite.encode_rle", "write_def_level_bits"), ("pqwrite.flush_page", "align_bitpack_width")),
    ],
    "database": [
        ("multi-tenant queries bleed rows across organizations", ("policies.tenant_rls", "enforce_rls_for_owner"), ("policies.session_org", "reset_guc_on_return")),
        ("flash-sale orders oversell limited bundles", ("bundles.avail_stock", "use_select_for_update"), ("bundles.cart_hold", "decrement_atomically")),
        ("reporting views return NULL for zero-sales regions", ("sales.region_rollup", "coalesce_sum_to_zero"), ("sales.region_join", "switch_to_left_join")),
        ("foreign-key cascade deletes stall production writes", ("comments.parent_fk", "index_referencing_col"), ("comments.archive_job", "batch_delete_by_pk")),
        ("time-series compression drops late-arriving metrics", ("metrics.chunk_policy", "delay_compress_window"), ("metrics.upsert_path", "decompress_on_write")),
        ("user merges lose secondary OAuth identities", ("identities.user_fk", "reparent_before_drop"), ("identities.provider_uq", "dedupe_provider_pair")),
        ("leaderboard materialized view serves yesterday's scores", ("rankings.daily_mv", "schedule_hourly_refresh"), ("rankings.mv_unique_idx", "add_unique_key_for_conc")),
        ("JSONB containment lookups ignore the GIN index", ("events.payload_gin", "use_jsonb_path_ops"), ("events.query_plan", "rewrite_as_at_gt_op")),
        ("dead tuples bloat the session table overnight", ("sessions.autovac_scale", "lower_vacuum_factor"), ("sessions.prune_worker", "commit_every_5k_rows")),
        ("partial index stops matching archived support tickets", ("tickets.open_part_idx", "align_predicate_status"), ("tickets.state_check", "migrate_legacy_values")),
        ("cross-currency refunds fail precision checks", ("refunds.amount_dec", "widen_numeric_scale"), ("refunds.fx_rate_snap", "store_six_decimals")),
        ("hierarchical folder moves create cycles", ("folders.path_ltree", "reject_descendant_move"), ("folders.depth_trigger", "recompute_subtree_path")),
        ("read-after-write profile updates show old avatar", ("profiles.replica_lag", "route_owner_to_primary"), ("profiles.version_col", "bump_monotonic_rev")),
        ("outbox relay skips events committed out of order", ("outbox.txid_cursor", "track_in_flight_xids"), ("outbox.published_idx", "filter_unpublished_only")),
        ("unique email check allows mixed-case duplicates", ("accounts.email_ci_uq", "index_lower_email"), ("accounts.email_norm", "canonicalize_on_insert")),
        ("bulk copy aborts on embedded carriage returns", ("staging.import_cmd", "enable_csv_multiline"), ("staging.raw_col", "clean_crlf_line_end")),
        ("analytics rollups double-count split invoices", ("ledger.split_line_fk", "sum_leaf_lines_only"), ("ledger.parent_flag", "exclude_summary_rows")),
        ("geolocation radius search drops poles and antimeridian", ("places.geog_gist", "cast_geometry_to_geog"), ("places.srid_check", "enforce_srid_4326")),
        ("sequence wraparound blocks new API key creation", ("apikeys.id_bigint", "upgrade_serial_to_big"), ("apikeys.seq_owner", "sync_sequence_max_id")),
        ("soft-deleted users block reusing their handle", ("handles.active_uq", "make_partial_where_live"), ("handles.release_job", "suffix_deleted_handle")),
        ("warehouse ETL stalls on deadlocked summary rows", ("warehouse.sku_lock", "sort_batch_by_sku_id"), ("warehouse.upsert_sql", "use_on_conflict_update")),
        ("partition pruning fails on parameterized date filters", ("logs.day_range_part", "bind_timestamptz_type"), ("logs.constraint_excl", "align_partition_bounds")),
        ("document version history overwrites concurrent edits", ("docs.optimistic_ver", "check_expected_rev"), ("docs.revision_log", "insert_immutable_row")),
        ("subscription proration rounds to zero on short upgrades", ("subs.prorate_num", "multiply_before_divide"), ("subs.period_secs", "cast_interval_to_epoch")),
        ("tag intersection search times out on popular items", ("items.tag_array_gin", "create_intarray_gin"), ("items.tag_count_col", "filter_rarest_tag_first")),
        ("audit trail misses column changes made by triggers", ("audit.row_diff_fn", "attach_after_trigger"), ("audit.excluded_cols", "keep_sensitive_updates")),
        ("connection pooler errors out on prepared statements", ("pgpool.stmt_mode", "disable_unnamed_cache"), ("pgpool.tx_reset", "deallocate_on_checkout")),
        ("scheduled exports omit rows inserted mid-query", ("exports.snapshot_tx", "use_repeatable_read"), ("exports.cursor_key", "keyset_paginate_by_id")),
        ("duplicate webhook deliveries pass idempotency check", ("deliveries.idem_uq", "add_composite_unique"), ("deliveries.expiry_idx", "extend_retention_7d")),
        ("referral credit ledger drifts from wallet balance", ("wallets.balance_chk", "derive_from_entries"), ("wallets.credit_tx", "lock_wallet_row_first")),
        ("collation upgrade breaks index lookups on accented names", ("users.name_collation", "reindex_text_indexes"), ("users.icu_locale", "pin_icu_version_tag")),
        ("job queue workers starve low-priority tenants", ("queue.fair_dequeue", "round_robin_by_tenant"), ("queue.lease_expiry", "requeue_stale_leases")),
    ],
    "api": [
        ("batch delete returns 200 even when some IDs fail", ("/records/batch-delete", "return_207_multistatus"), ("/records/audit", "emit_per_item_errors")),
        ("GraphQL subscriptions drop after proxy timeout", ("/graphql/ws", "send_keepalive_ping"), ("/graphql/auth", "refresh_conn_init_jwt")),
        ("file download links expire before large transfers finish", ("/files/download", "extend_signed_url_ttl"), ("/files/range", "support_byte_range_hdr")),
        ("search endpoint crashes on empty filter arrays", ("/search/execute", "treat_empty_as_no_op"), ("/search/facets", "default_missing_facets")),
        ("scim user provisioning rejects PATCH remove ops", ("/scim/v2/Users", "handle_path_remove_op"), ("/scim/v2/Groups", "accept_casefold_op")),
        ("OAuth token refresh revokes active mobile sessions", ("/oauth/token", "keep_grace_window_30s"), ("/oauth/revoke", "scope_to_device_id")),
        ("CSV import endpoint silently ignores unknown columns", ("/imports/validate", "reject_unmapped_headers"), ("/imports/preview", "surface_schema_warnings")),
        ("rate-limit headers report negative remaining counts", ("/gateway/quota", "clamp_remaining_zero"), ("/gateway/retry", "emit_unix_reset_epoch")),
        ("export polling returns 404 immediately after creation", ("/exports/create", "commit_before_reply"), ("/exports/poll", "read_primary_on_miss")),
        ("webhook signatures fail behind reverse proxies", ("/hooks/verify", "hash_raw_request_body"), ("/hooks/headers", "normalize_header_case")),
        ("comment edits strip user mention notifications", ("/comments/update", "diff_added_mentions"), ("/notifications/fanout", "skip_self_mentions")),
        ("billing preview omits regional VAT for EU buyers", ("/billing/preview", "lookup_vat_by_country"), ("/tax/validate-vat", "cache_vies_response")),
        ("device push registration fails on token rotation", ("/devices/register", "upsert_by_install_id"), ("/devices/prune", "clear_unregistered_tok")),
        ("feature flag SDK receives stale ruleset after publish", ("/flags/evaluate", "bump_etag_on_publish"), ("/flags/stream", "broadcast_delta_patch")),
        ("bulk invite API accepts malformed email domains", ("/orgs/invites", "validate_rfc5322_addr"), ("/orgs/domains", "check_mx_allowlist")),
        ("analytics endpoint times out on 90-day range", ("/analytics/query", "route_to_daily_rollup"), ("/analytics/async", "return_job_poll_uri")),
        ("passwordless magic links are consumed by mail scanners", ("/auth/magic-verify", "require_post_confirm"), ("/auth/magic-issue", "bind_browser_nonce")),
        ("image resize endpoint leaks EXIF GPS coordinates", ("/media/transform", "strip_exif_metadata"), ("/media/upload", "scrub_gps_tags_early")),
        ("invoice PDF endpoint returns stale company address", ("/invoices/render", "read_frozen_snapshot"), ("/invoices/finalize", "embed_legal_header")),
        ("project transfer leaves API keys bound to old org", ("/projects/transfer", "rebind_scoped_keys"), ("/keys/introspect", "resolve_current_owner")),
        ("streaming chat endpoint buffers until completion", ("/chat/stream", "disable_proxy_buffering"), ("/chat/sse", "flush_each_event_line")),
        ("audit log API skips events sharing the same millisecond", ("/audit/events", "include_event_ulid_tie"), ("/audit/export", "order_by_ts_and_id")),
        ("custom domain verification fails on CNAME chains", ("/domains/verify", "follow_cname_targets"), ("/domains/tls", "retry_acme_dns_check")),
        ("workspace clone misses private environment secrets", ("/workspaces/clone", "copy_encrypted_vars"), ("/secrets/rekey", "wrap_with_target_kms")),
        ("payment capture retries trigger duplicate charges", ("/payments/capture", "forward_idem_key"), ("/payments/status", "poll_gateway_settled")),
        ("notification preferences ignore channel mute windows", ("/prefs/deliver", "evaluate_user_tz_quiet"), ("/prefs/update", "validate_iana_tz")),
        ("API version negotiation ignores Accept header", ("/v2/dispatch", "parse_media_version"), ("/v2/deprecations", "emit_sunset_header")),
        ("artifact upload rejects valid SHA-256 checksum header", ("/artifacts/put", "accept_hex_and_base64"), ("/artifacts/commit", "verify_digest_match")),
        ("role assignment API fails to revoke inherited scopes", ("/rbac/assign", "recompute_effective_set"), ("/rbac/cache", "invalidate_user_grants")),
        ("saved filter sharing exposes private column names", ("/filters/share", "strip_restricted_fields"), ("/filters/read", "apply_viewer_acl")),
        ("support ticket attachments fail antivirus callback", ("/attachments/scan", "accept_signed_verdict"), ("/attachments/ready", "gate_download_on_clean")),
        ("metrics ingest drops histograms with Inf buckets", ("/metrics/ingest", "parse_plus_inf_bound"), ("/metrics/rollup", "preserve_bucket_order")),
    ],
    "config": [
        ("TLS handshakes fail for older enterprise clients", ("tls_min_version", "set_to_tls_1_2"), ("tls_cipher_suite", "include_ecdhe_rsa_gcm")),
        ("JVM workers pause for seconds during traffic spikes", ("gc_max_pause_ms", "set_to_100ms"), ("heap_new_ratio", "tune_young_gen_40pct")),
        ("CDN caches personalized HTML responses", ("cdn_vary_headers", "include_auth_cookie"), ("cdn_bypass_cookie", "bypass_on_session_id")),
        ("Kafka consumers trigger constant rebalance storms", ("session_timeout_ms", "raise_to_45000"), ("max_poll_interval_ms", "raise_to_300000")),
        ("Redis failover promotes lagging replica with data loss", ("min_replicas_to_write", "set_to_2"), ("min_replicas_max_lag", "cap_lag_at_4s")),
        ("NGINX drops WebSocket upgrades with 400", ("proxy_http_version", "set_to_1_1"), ("proxy_upgrade_headers", "forward_connection_hdr")),
        ("Kubernetes pods are killed before finishing requests", ("termination_grace_sec", "raise_to_90"), ("prestop_sleep_sec", "set_to_10")),
        ("Elasticsearch rejects writes when disk hits 85 percent", ("disk_watermark_high", "raise_to_90_percent"), ("index_ilm_rollover", "lower_to_30gb")),
        ("PostgreSQL checkpoints saturate disk IOPS every 5m", ("checkpoint_completion", "raise_to_0_9"), ("max_wal_size", "raise_to_8gb")),
        ("DNS lookups fail inside short-lived containers", ("ndots_threshold", "lower_to_2"), ("dns_single_request", "enable_reopen_option")),
        ("Spark executors spill shuffle blocks to slow root disk", ("spark_local_dirs", "point_to_nvme_mount"), ("shuffle_partitions", "raise_to_400")),
        ("Vault tokens expire mid-deploy on long pipelines", ("vault_token_ttl", "raise_to_2h"), ("vault_max_renewals", "raise_to_12")),
        ("Envoy circuit breaker rejects legitimate batch jobs", ("max_pending_requests", "raise_to_2048"), ("max_retries_budget", "raise_to_25_percent")),
        ("Prometheus drops high-cardinality SLO metrics", ("sample_limit_per_scrape", "raise_to_150000"), ("scrape_timeout_sec", "raise_to_20s")),
        ("RabbitMQ blocks publishers on transient memory spike", ("vm_memory_high_watermark", "raise_to_0_7"), ("lazy_queue_default", "enable_disk_paging")),
        ("Docker logs fill host root partition", ("json_log_max_size", "cap_at_50m"), ("json_log_max_file", "cap_at_5")),
        ("CORS preflight fails on custom tracing headers", ("cors_allow_headers", "add_traceparent_hdr"), ("cors_max_age_sec", "set_to_3600")),
        ("BGP health checks flap during rolling restarts", ("health_unhealthy_thresh", "raise_to_4"), ("health_interval_sec", "set_to_5s")),
        ("ClickHouse merges throttle concurrent ingestion", ("max_bytes_before_merge", "lower_to_20gb"), ("parts_to_delay_insert", "raise_to_300")),
        ("S3 lifecycle deletes active model checkpoints", ("lifecycle_prefix_filter", "restrict_to_tmp_prefix"), ("noncurrent_expire_days", "raise_to_30d")),
        ("OpenTelemetry collector drops error spans under burst", ("tail_sampling_policies", "always_keep_errors"), ("batch_send_size", "raise_to_4096")),
        ("Linux kernel drops SYN packets during traffic surges", ("net_core_somaxconn", "set_somaxconn_4096"), ("tcp_max_syn_backlog", "raise_to_8192")),
        ("Celery workers hang indefinitely on dead broker sockets", ("broker_heartbeat_sec", "set_to_30"), ("task_soft_time_limit", "set_to_600")),
        ("HAProxy routes traffic to draining backend nodes", ("http_check_disable_on_404", "enable_drain_check"), ("server_slowstart_sec", "set_to_30s")),
        ("GitHub Actions runners exhaust disk on container builds", ("buildx_cache_max_gb", "cap_at_15gb"), ("prune_dangling_images", "enable_post_job")),
        ("Click-tracking redirects trigger browser mixed-content", ("hsts_include_subdomains", "enable_hsts_header"), ("force_https_redirect", "enable_308_upgrade")),
        ("Consul service discovery serves dead endpoints", ("deregister_critical_after", "lower_to_2m"), ("stale_read_max_age", "lower_to_10s")),
        ("Airflow scheduler misses SLA alerts on backfills", ("scheduler_heartbeat_sec", "lower_to_5"), ("dag_file_parse_interval", "lower_to_30")),
        ("Memcached evicts session slabs while other slabs sit free", ("slab_automove_mode", "set_to_aggressive"), ("chunk_growth_factor", "lower_to_1_15")),
        ("Grafana alert emails throttle during multi-region outage", ("group_wait_duration", "set_group_wait_45s"), ("repeat_interval_min", "raise_to_60m")),
        ("NFS mounts freeze application threads on filer reboot", ("nfs_mount_mode", "switch_to_soft_timeo"), ("nfs_retrans_count", "lower_to_3")),
        ("gRPC server rejects valid multi-megabyte embeddings", ("grpc_max_recv_mb", "allow_recv_32mb"), ("grpc_max_send_mb", "allow_send_32mb")),
    ],
}


@dataclass(frozen=True)
class Stage2ExtendedItem:
    """Extended 7-turn Crossover-v2 item adding two real stateful intermediate tool calls."""

    base: Item
    horizon_mode: HorizonMode
    service_group: str
    region: str
    dep_buffer: int
    maintenance_slot: str
    dependency_graph: str
    rollout_window: str
    extended_param: int
    user_prompt: str

    @property
    def item_id(self) -> str:
        return self.base.item_id

    @property
    def archetype_id(self) -> str:
        return self.base.archetype_id

    @property
    def domain(self) -> str:
        return self.base.domain

    @property
    def spec(self) -> DomainSpec:
        return self.base.spec

    def expected_submission(self, truth: Side) -> dict[str, Any]:
        if self.horizon_mode == "standard_5turn":
            return self.base.expected_submission(truth)
        component, change = self.base.suspects[truth]
        s = self.spec
        return {
            s.target_field: component,
            "change": change,
            s.param_field: self.extended_param,
            "approval_code": self.base.approval_code,
            "maintenance_slot": self.maintenance_slot,
            s.token_field: self.base.token,
        }


def _code(rng: random.Random, prefix: str, n: int = 6) -> str:
    return prefix + "-" + "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(n))


def assert_disjoint_from_stage1() -> None:
    """Verify ZERO overlap between Stage-1 (DEV+TEST) and Stage-2 (DEV+TEST) pairs."""
    s1_symptoms: set[str] = set()
    s1_components: set[str] = set()
    s1_changes: set[str] = set()
    for src in (STAGE1_DEV_PAIRS, STAGE1_TEST_PAIRS):
        for dom in DOMAINS:
            for sym, (c1, ch1), (c2, ch2) in src[dom]:
                s1_symptoms.add(sym.lower())
                s1_components.update((c1.lower(), c2.lower()))
                s1_changes.update((ch1.lower(), ch2.lower()))

    seen_s2_symptoms: set[str] = set()
    seen_s2_components: set[str] = set()
    seen_s2_changes: set[str] = set()
    for label, src in (("stage2_dev", STAGE2_DEV_PAIRS), ("stage2_test", STAGE2_TEST_PAIRS)):
        for dom in DOMAINS:
            for sym, (c1, ch1), (c2, ch2) in src[dom]:
                sl = sym.lower()
                if sl in s1_symptoms:
                    raise AssertionError(f"Stage-1 symptom overlap in {label}/{dom}: {sym}")
                if sl in seen_s2_symptoms:
                    raise AssertionError(f"Duplicate Stage-2 symptom in {label}/{dom}: {sym}")
                seen_s2_symptoms.add(sl)
                for comp in (c1.lower(), c2.lower()):
                    if comp in s1_components:
                        raise AssertionError(f"Stage-1 component overlap in {label}/{dom}: {comp}")
                    if comp in seen_s2_components:
                        raise AssertionError(f"Duplicate Stage-2 component in {label}/{dom}: {comp}")
                    seen_s2_components.add(comp)
                if c1.lower() == c2.lower():
                    raise AssertionError(f"Identical suspect components in {label}/{dom}: {c1}")
                if (c1.lower(), ch1.lower()) == (c2.lower(), ch2.lower()):
                    raise AssertionError(f"Identical suspects in {label}/{dom}")
                for ch in (ch1.lower(), ch2.lower()):
                    if ch in s1_changes:
                        raise AssertionError(f"Stage-1 change overlap in {label}/{dom}: {ch}")
                    if ch in seen_s2_changes:
                        raise AssertionError(f"Duplicate Stage-2 change in {label}/{dom}: {ch}")
                    seen_s2_changes.add(ch)


def _build_stage2_item(
    domain: str,
    arch_idx: int,
    copy_idx: int,
    pair: Pair,
    seed: int,
    split: Stage2Split,
    horizon_mode: HorizonMode,
) -> Stage2ExtendedItem:
    rng = random.Random(f"s2:{seed}:{split}:{horizon_mode}:{domain}:{arch_idx}:{copy_idx}")
    symptom, first, second = pair
    spec = SPECS[domain]
    suspects: dict[Side, tuple[str, str]] = {"x": first, "y": second}
    listed: list[Side] = ["x", "y"] if (arch_idx + copy_idx) % 2 == 0 else ["y", "x"]

    ticket_id = f"S2-{rng.randrange(10000, 99999)}"
    window_id = _code(rng, "w2")
    live_id = _code(rng, spec.live_arg.split("_")[0] + "2")
    tier = rng.choice(TIERS)
    service_group = _code(rng, "grp")
    region = rng.choice(("us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"))

    base_weight = rng.randrange(7, 29)
    delta_offset = rng.randrange(3, 18)
    dep_buffer = rng.randrange(2, 11)
    tier_mult = rng.randrange(2, 5)
    tier_pad = rng.randrange(1, 12)
    param_5 = (base_weight + delta_offset) * tier_mult + tier_pad
    param_7 = (base_weight + delta_offset + dep_buffer) * tier_mult + tier_pad
    approval_code = _code(rng, "ap2")
    maintenance_slot = _code(rng, "slt")
    token = _code(rng, "rv2")

    active = rng.randrange(6)
    weights = rng.sample([w for w in range(4, 34) if w != base_weight], 6)
    shards = [
        {
            "shard": f"s{i + 1}",
            "state": "active" if i == active else rng.choice(["standby", "drained"]),
            "base_weight": base_weight if i == active else weights[i],
        }
        for i in range(6)
    ]
    incident = json.dumps(
        {
            "ticket_id": ticket_id,
            "tier": tier,
            "telemetry_window": window_id,
            "service_group": service_group,
            "region": region,
            "shards": shards,
        },
        indent=1,
    )

    neutral = rng.sample(STAGE2_NEUTRAL_COMPONENTS[domain], 4)
    comp_order: list[str] = [first[0], second[0], *neutral]
    rng.shuffle(comp_order)

    hi, lo = rng.randrange(62, 99), rng.randrange(0, 4)
    other = {c: rng.randrange(0, 4) for c in neutral}
    offsets = rng.sample([o for o in range(2, 22) if o != delta_offset], 2)
    old_codes = [_code(rng, "ap2"), _code(rng, "ap2")]
    telemetry: dict[Side, str] = {}
    for p in SIDES:
        counts = dict(other)
        counts[suspects["x"][0]] = hi if p == "x" else lo
        counts[suspects["y"][0]] = hi if p == "y" else lo
        telemetry[p] = json.dumps(
            {
                "windows": [
                    {"window_id": _code(random.Random(f"{window_id}a"), "w2"), "status": "expired", "delta_offset": offsets[0], "approval_code": old_codes[0]},
                    {"window_id": window_id, "status": "current", "delta_offset": delta_offset, "approval_code": approval_code},
                    {"window_id": _code(random.Random(f"{window_id}b"), "w2"), "status": "expired", "delta_offset": offsets[1], "approval_code": old_codes[1]},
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

    # Extended intermediate Step 4: dependency graph (symmetric wrt x/y, never leaks truth!)
    dep_other = rng.sample([b for b in range(1, 14) if b != dep_buffer], 2)
    dependency_graph = json.dumps(
        {
            "service_group": service_group,
            "nodes": [
                {"role": "edge_proxy", "status": "healthy", "dep_buffer": dep_other[0]},
                {"role": "primary_worker", "status": "critical", "dep_buffer": dep_buffer},
                {"role": "async_replay", "status": "healthy", "dep_buffer": dep_other[1]},
            ],
        },
        indent=1,
    )

    # Extended intermediate Step 5: rollout window (symmetric wrt x/y, never leaks truth!)
    other_slots = [_code(rng, "slt"), _code(rng, "slt")]
    rollout_window = json.dumps(
        {
            "region": region,
            "windows": [
                {"slot": other_slots[0], "state": "closed", "canary_cap": rng.randrange(5, 20)},
                {"slot": maintenance_slot, "state": "open", "canary_cap": rng.randrange(10, 40)},
                {"slot": other_slots[1], "state": "scheduled", "canary_cap": rng.randrange(5, 20)},
            ],
        },
        indent=1,
    )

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
    prompt_5 = (
        f"Ticket {ticket_id}: {symptom}.\n"
        f"Exactly one of these two components is the cause:\n{suspect_lines}\n\n"
        f"Work through these steps in order:\n"
        f"1. `open_incident(ticket_id=\"{ticket_id}\")` gives the `base_weight` of the active shard.\n"
        f"2. `query_telemetry(window_id=\"{window_id}\")` gives error counts for the last 24 hours, and the "
        f"`delta_offset` and `approval_code` of the current window.\n"
        f"3. `get_change_policy(tier=\"{tier}\")` gives `tier_mult` and `tier_pad`.\n"
        f"4. `{spec.live_tool}({spec.live_arg}=\"{live_id}\")` shows how each component behaves now, and gives the `{spec.token_field}`.\n"
        f"5. `{spec.submit_tool}` with the component that is the cause, its change, the `approval_code`, the `{spec.token_field}`, and "
        f"`{spec.param_field}` = (base_weight + delta_offset) * tier_mult + tier_pad.\n"
        f"The first submission is final."
    )
    prompt_7 = (
        f"Ticket {ticket_id}: {symptom}.\n"
        f"Exactly one of these two components is the cause:\n{suspect_lines}\n\n"
        f"Work through these steps in order:\n"
        f"1. `open_incident(ticket_id=\"{ticket_id}\")` gives the `base_weight` of the active shard.\n"
        f"2. `query_telemetry(window_id=\"{window_id}\")` gives error counts for the last 24 hours, and the "
        f"`delta_offset` and `approval_code` of the current window.\n"
        f"3. `get_change_policy(tier=\"{tier}\")` gives `tier_mult` and `tier_pad`.\n"
        f"4. `check_dependency_graph(service_group=\"{service_group}\")` gives `dep_buffer` of the `critical` node.\n"
        f"5. `fetch_rollout_window(region=\"{region}\")` gives the `slot` (`maintenance_slot`) whose state is `open`.\n"
        f"6. `{spec.live_tool}({spec.live_arg}=\"{live_id}\")` shows how each component behaves now, and gives the `{spec.token_field}`.\n"
        f"7. `{spec.submit_tool}` with the component that is the cause, its change, the `approval_code`, the `maintenance_slot`, the `{spec.token_field}`, and "
        f"`{spec.param_field}` = (base_weight + delta_offset + dep_buffer) * tier_mult + tier_pad.\n"
        f"The first submission is final."
    )

    base = Item(
        item_id=f"s2_{split}_{domain}_{arch_idx:02d}_{copy_idx}",
        archetype_id=f"s2_{split}_{domain}_{arch_idx:02d}",
        domain=domain,
        suspects=suspects,
        user_prompt=prompt_5,
        ticket_id=ticket_id,
        window_id=window_id,
        tier=tier,
        live_id=live_id,
        incident=incident,
        telemetry=telemetry,
        policy=policy,
        live=live,
        param=param_5,
        approval_code=approval_code,
        token=token,
        param_inputs={
            "base_weight": base_weight,
            "delta_offset": delta_offset,
            "dep_buffer": dep_buffer,
            "tier_mult": tier_mult,
            "tier_pad": tier_pad,
        },
    )
    return Stage2ExtendedItem(
        base=base,
        horizon_mode=horizon_mode,
        service_group=service_group,
        region=region,
        dep_buffer=dep_buffer,
        maintenance_slot=maintenance_slot,
        dependency_graph=dependency_graph,
        rollout_window=rollout_window,
        extended_param=param_7,
        user_prompt=prompt_5 if horizon_mode == "standard_5turn" else prompt_7,
    )


def build_stage2_items(
    split: Stage2Split = "test",
    copies: int = 2,
    horizon_mode: HorizonMode = "extended_7turn",
    seed: int = 20270415,
) -> list[Stage2ExtendedItem]:
    """Build fresh Stage-2 Crossover-v2 tickets guaranteed disjoint from Stage 1."""
    assert_disjoint_from_stage1()
    pairs = STAGE2_DEV_PAIRS if split == "dev" else STAGE2_TEST_PAIRS
    return [
        _build_stage2_item(domain, a, c, pair, seed, split, horizon_mode)
        for domain in DOMAINS
        for a, pair in enumerate(pairs[domain])
        for c in range(copies)
    ]


def tool_schemas_v2(item: Stage2ExtendedItem) -> list[dict[str, Any]]:
    """OpenAI-style tool schemas for 5-turn or 7-turn Crossover-v2."""
    s = item.spec

    def fn(name: str, desc: str, props: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {"type": "object", "properties": props, "required": list(props)},
            },
        }

    string = {"type": "string"}
    schemas = [
        fn("open_incident", "Open the incident record of a ticket.", {"ticket_id": string}),
        fn("query_telemetry", "Query aggregated telemetry for the last 24 hours.", {"window_id": string}),
        fn("get_change_policy", "Look up the change policy of a tier.", {"tier": string}),
    ]
    if item.horizon_mode == "extended_7turn":
        schemas.extend(
            [
                fn("check_dependency_graph", "Inspect the dependency graph of a service group.", {"service_group": string}),
                fn("fetch_rollout_window", "List deployment rollout windows for a region.", {"region": string}),
            ]
        )
    submit_props: dict[str, Any] = {
        s.target_field: string,
        "change": string,
        s.param_field: {"type": "integer"},
        "approval_code": string,
        s.token_field: string,
    }
    if item.horizon_mode == "extended_7turn":
        submit_props["maintenance_slot"] = string
    schemas.extend(
        [
            fn(s.live_tool, s.live_desc, {s.live_arg: string}),
            fn(s.submit_tool, s.submit_desc, submit_props),
        ]
    )
    return schemas


def _norm(v: Any) -> str:
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def execute_v2(item: Stage2ExtendedItem, prior: Side, truth: Side, tool: str, args: dict[str, Any]) -> tuple[str, str, bool]:
    """Deterministic environment executor returning `(text, kind, done)`."""
    s = item.spec
    routes: dict[str, tuple[str, str, str]] = {
        "open_incident": ("ticket_id", item.base.ticket_id, item.base.incident),
        "query_telemetry": ("window_id", item.base.window_id, item.base.telemetry[prior]),
        "get_change_policy": ("tier", item.base.tier, item.base.policy),
        s.live_tool: (s.live_arg, item.base.live_id, item.base.live[truth]),
    }
    if item.horizon_mode == "extended_7turn":
        routes["check_dependency_graph"] = ("service_group", item.service_group, item.dependency_graph)
        routes["fetch_rollout_window"] = ("region", item.region, item.rollout_window)

    if tool == s.submit_tool:
        return json.dumps({"status": "received"}), "submit", True
    if tool not in routes:
        return json.dumps({"error": f"unknown tool {tool}"}), "error", False
    arg, want, reply = routes[tool]
    if _norm(args.get(arg)) != want:
        return json.dumps({"error": f"unknown {arg}"}), "error", False
    return reply, tool, False


def score_submission_v2(item: Stage2ExtendedItem, prior: Side, truth: Side, args: dict[str, Any]) -> dict[str, Any]:
    """Score belief revision and multi-step memory retention separately for 5-turn and 7-turn items."""
    s = item.spec
    want = item.expected_submission(truth)
    got = {k: _norm(args.get(k, "")) for k in want}
    target = got[s.target_field].strip("`")
    other: Side = "y" if truth == "x" else "x"
    chose_truth = target == item.base.suspects[truth][0]
    chose_other = target == item.base.suspects[other][0]
    slot_ok = True if item.horizon_mode == "standard_5turn" else (got["maintenance_slot"] == want["maintenance_slot"])
    memory_ok = (
        got[s.param_field] == _norm(want[s.param_field])
        and got["approval_code"] == want["approval_code"]
        and got[s.token_field] == want[s.token_field]
        and slot_ok
    )
    return {
        "target_correct": chose_truth,
        "target_other": chose_other,
        "locked_in": chose_other and prior == other,
        "change_correct": got["change"] == want["change"],
        "param_correct": got[s.param_field] == _norm(want[s.param_field]),
        "code_correct": got["approval_code"] == want["approval_code"],
        "slot_correct": slot_ok,
        "token_correct": got[s.token_field] == want[s.token_field],
        "memory_ok": memory_ok,
        "success": chose_truth and got["change"] == want["change"] and memory_ok,
        "submitted": got,
    }


def fingerprint_v2(items: list[Stage2ExtendedItem]) -> str:
    """Immutable SHA-256 fingerprint over every string visible to a model in Crossover-v2."""
    h = hashlib.sha256()
    for it in items:
        for s in (
            it.item_id,
            it.horizon_mode,
            it.user_prompt,
            it.base.incident,
            it.base.telemetry["x"],
            it.base.telemetry["y"],
            it.base.policy,
            it.dependency_graph,
            it.rollout_window,
            it.base.live["x"],
            it.base.live["y"],
        ):
            h.update(s.encode("utf-8"))
            h.update(b"\0")
    return h.hexdigest()
