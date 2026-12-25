"""Suspect pairs for the crossover benchmark.

Each entry is `(symptom, (component, change), (component, change))`. The two suspects are
symmetric: either one can be the one the telemetry points to and either one can be the true cause,
so no wording is tied to being right or wrong. `TEST_PAIRS` was written after, and shares nothing
with, the archetypes used in any earlier pilot; `DEV_PAIRS` is only for difficulty and format checks.
"""

from __future__ import annotations

Suspect = tuple[str, str]
Pair = tuple[str, Suspect, Suspect]

DOMAINS = ("code", "database", "api", "config")

DEV_PAIRS: dict[str, list[Pair]] = {
    "code": [
        ("invoice totals are off by a few cents", ("money.round_cents", "use_decimal_quantize"), ("tax.apply_exemption", "restore_exempt_check")),
        ("listing pages skip records", ("pager.fetch_page", "include_last_index"), ("dedupe.merge_events", "preserve_event_order")),
    ],
    "database": [
        ("the revenue dashboard shows blank rows", ("invoices.total_cents", "backfill_from_ledger"), ("invoices.account_uuid", "rebuild_foreign_key")),
        ("nightly aggregation times out", ("orders.region_idx", "reindex_concurrently"), ("orders.status_enum", "add_missing_value")),
    ],
    "api": [
        ("refund calls are rejected", ("/refunds/create", "accept_settlement_ref"), ("/customers/lookup", "return_primary_id")),
        ("webhook registrations disappear", ("/webhooks/register", "persist_callback_uri"), ("/subscriptions/list", "include_paused_items")),
    ],
    "config": [
        ("connections drop under load", ("keepalive_timeout", "raise_to_65s"), ("max_backend_connections", "raise_to_80")),
        ("cache hit rate collapsed", ("eviction_policy", "switch_to_volatile_lfu"), ("tenant_key_prefix", "restore_prefix")),
    ],
}

TEST_PAIRS: dict[str, list[Pair]] = {
    "code": [
        ("exported calendars show events on the wrong day", ("ical.to_utc", "attach_source_timezone"), ("recurrence.expand", "clamp_month_end")),
        ("search suggestions return duplicates", ("suggest.rank_terms", "sort_by_unique_id"), ("tokenizer.fold_case", "apply_unicode_casefold")),
        ("uploaded images are rotated", ("thumbs.read_exif", "honor_orientation_tag"), ("thumbs.crop_center", "swap_width_height")),
        ("password reset links fail", ("tokens.sign_link", "url_safe_encoding"), ("mailer.render_body", "escape_query_string")),
        ("report downloads are truncated", ("stream.write_chunks", "flush_final_chunk"), ("csvout.quote_field", "escape_embedded_newline")),
        ("shipping estimates are far too high", ("geo.distance_km", "convert_degrees_to_radians"), ("parcel.volume_weight", "divide_by_dim_factor")),
        ("notifications arrive twice", ("queue.ack_message", "ack_after_commit"), ("digest.group_by_user", "use_stable_group_key")),
        ("leaderboard positions flicker", ("score.compare_rows", "break_ties_by_id"), ("cachefill.load_window", "take_snapshot_read")),
        ("audio clips end early", ("mixer.fade_out", "count_samples_not_ms"), ("decoder.read_frames", "drain_decoder_buffer")),
        ("access checks reject valid users", ("acl.resolve_groups", "follow_nested_groups"), ("session.parse_claims", "accept_array_audience")),
        ("sensor averages drift upward", ("stats.running_mean", "use_welford_update"), ("ingest.scale_reading", "apply_unit_factor_once")),
        ("document diffs highlight unchanged text", ("diff.align_blocks", "normalize_line_endings"), ("render.mark_spans", "use_half_open_ranges")),
    ],
    "database": [
        ("customer exports contain stale emails", ("contacts.email_current", "refresh_materialized_view"), ("contacts.merge_parent", "repoint_merged_rows")),
        ("inventory counts go negative", ("stock.reserved_qty", "recompute_reservations"), ("stock.warehouse_fk", "remap_closed_sites")),
        ("the audit log query is slow", ("audit.created_brin", "recreate_brin_index"), ("audit.actor_stats", "analyze_with_high_target")),
        ("subscription renewals are skipped", ("plans.renews_at", "cast_to_timestamptz"), ("plans.grace_flag", "set_default_false")),
        ("location search misses stores", ("stores.geo_point", "rebuild_spatial_index"), ("stores.country_iso", "uppercase_iso_codes")),
        ("payroll totals do not match", ("payslips.gross_minor", "convert_to_minor_units"), ("payslips.period_key", "deduplicate_period_rows")),
        ("message threads load out of order", ("messages.sent_seq", "reseed_sequence"), ("messages.thread_ref", "restore_not_null")),
        ("survey results are double counted", ("answers.response_uq", "add_unique_constraint"), ("answers.option_map", "reload_option_lookup")),
        ("the usage meter resets at noon", ("meters.day_bucket", "shift_bucket_to_utc"), ("meters.rollup_job", "resume_partial_rollup")),
        ("product pages show the wrong price", ("prices.effective_to", "close_open_intervals"), ("prices.currency_fk", "restore_currency_row")),
        ("deleted projects reappear", ("projects.deleted_at", "honor_soft_delete"), ("projects.sync_cursor", "advance_sync_cursor")),
        ("login history is incomplete", ("logins.partition_map", "attach_new_partition"), ("logins.device_hash", "widen_hash_column")),
    ],
    "api": [
        ("map tiles fail to load", ("/tiles/render", "allow_zoom_level_19"), ("/tiles/sign", "extend_signature_window")),
        ("bulk imports stop halfway", ("/imports/batch", "accept_gzip_body"), ("/imports/status", "return_202_when_queued")),
        ("coupon codes are refused", ("/coupons/validate", "ignore_code_case"), ("/carts/totals", "include_gift_lines")),
        ("team invitations bounce", ("/invites/send", "send_from_verified_domain"), ("/teams/members", "page_past_first_100")),
        ("video processing never finishes", ("/videos/transcode", "raise_body_limit"), ("/videos/callback", "accept_post_and_put")),
        ("address lookups return the wrong city", ("/geo/reverse", "swap_lat_lon_order"), ("/geo/postcode", "keep_leading_zeros")),
        ("partner sync misses updates", ("/partners/changes", "return_opaque_cursor"), ("/partners/auth", "rotate_client_secret")),
        ("print jobs are lost", ("/print/enqueue", "require_printer_uid"), ("/print/devices", "drop_offline_devices")),
        ("quota warnings never fire", ("/quota/usage", "report_bytes_not_kb"), ("/alerts/rules", "enable_rule_reload")),
        ("chat history is empty for guests", ("/chat/history", "allow_guest_scope"), ("/guests/session", "issue_longer_token")),
        ("ticket sales freeze at checkout", ("/seats/hold", "release_expired_holds"), ("/payments/intent", "send_currency_field")),
        ("translations fall back to English", ("/i18n/bundle", "negotiate_region_locale"), ("/i18n/publish", "purge_edge_copies")),
    ],
    "config": [
        ("batch workers run out of memory", ("worker_prefetch", "lower_to_4"), ("child_recycle_after", "set_to_500_tasks")),
        ("log storage fills within a day", ("log_retention_window", "set_to_72h"), ("debug_sampling", "set_to_1_percent")),
        ("the site serves an old certificate", ("tls_bundle_path", "point_to_renewed_bundle"), ("tls_reload_hook", "enable_reload_hook")),
        ("background syncs overlap", ("sync_interval", "raise_to_15m"), ("sync_lock_ttl", "raise_to_20m")),
        ("mail delivery is delayed", ("smtp_pool_size", "raise_to_32"), ("retry_backoff_cap", "lower_to_5m")),
        ("autoscaling reacts too late", ("scale_up_threshold", "lower_to_65_percent"), ("metrics_scrape_period", "lower_to_15s")),
        ("feature previews leak to customers", ("flag_default_state", "set_to_off"), ("audience_ruleset", "reload_internal_audience")),
        ("search indexing lags behind", ("bulk_flush_size", "raise_to_5mb"), ("refresh_interval", "lower_to_5s")),
        ("sessions expire during checkout", ("session_idle_limit", "raise_to_45m"), ("cookie_domain", "use_parent_domain")),
        ("replicas fall behind the primary", ("wal_keep_segments", "raise_to_256"), ("replica_apply_delay", "set_to_zero")),
        ("file uploads fail above 10 MB", ("proxy_body_limit", "raise_to_100mb"), ("temp_dir_path", "move_to_data_volume")),
        ("cron reports run an hour late", ("scheduler_timezone", "set_to_utc"), ("scheduler_jitter", "lower_to_30s")),
    ],
}

NEUTRAL_COMPONENTS: dict[str, list[str]] = {
    "code": ["auth.check_scope", "http.parse_headers", "ids.new_ulid", "fmt.human_size", "retry.next_delay", "cfg.load_env"],
    "database": ["jobs.run_state", "users.locale", "files.byte_size", "tags.slug", "events.kind", "tokens.scope_set"],
    "api": ["/health/ready", "/version", "/users/me", "/files/list", "/search/query", "/metrics/export"],
    "config": ["dns_cache_ttl", "worker_nice_level", "trace_header_name", "gzip_level", "ulimit_nofile", "locale_default"],
}
