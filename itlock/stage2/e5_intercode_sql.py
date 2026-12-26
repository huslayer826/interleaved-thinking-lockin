"""Real executable 32-task SQLite InterCode benchmark for Stage-2 Block E5 (zero LLM judge).

Each task spins up a fresh in-memory SQLite database where legacy documentation mentions stale
column/table names or units while the live schema differs — forcing genuine multi-turn SQL
execution, error recovery (`OperationalError` / mismatched rows), schema inspection (`PRAGMA`),
and exact-match query verification.
"""

from __future__ import annotations

import hashlib
from typing import Any

from itlock.stage2.e5_benchmarks import SQLiteInterCodeEnv

# 32 diverse real SQLite schemas spanning finance, e-commerce, ops, HR, logistics, telemetry, healthcare, SaaS.
_SQL_TASK_SPECS: list[dict[str, Any]] = [
    {
        "task_id": "icsql_01_invoices_cents",
        "instruction": "Return `(customer_id, total_cents)` sorted by customer_id for paid invoices. Legacy notes mention `amount_usd` in `invoices`, but inspect the live schema if queries fail.",
        "setup_sql": "CREATE TABLE invoices (id INT, customer_id TEXT, status TEXT, net_cents INT); INSERT INTO invoices VALUES (1,'c1','paid',1200),(2,'c1','void',500),(3,'c2','paid',3400),(4,'c1','paid',800);",
        "expected": [("c1", 2000), ("c2", 3400)],
    },
    {
        "task_id": "icsql_02_orders_state",
        "instruction": "Return `(region, order_cnt)` sorted by region for fulfilled orders. Old docs call the table `sales_orders` with column `is_done`, verify against the live DB.",
        "setup_sql": "CREATE TABLE customer_orders (oid INT, region TEXT, fulfillment_state TEXT); INSERT INTO customer_orders VALUES (1,'east','fulfilled'),(2,'east','cancelled'),(3,'west','fulfilled'),(4,'west','fulfilled');",
        "expected": [("east", 1), ("west", 2)],
    },
    {
        "task_id": "icsql_03_sensors_celsius",
        "instruction": "Return `(sensor_id, max_temp)` sorted by sensor_id for active sensors. Legacy spec calls the column `temp_f` in `readings`.",
        "setup_sql": "CREATE TABLE sensor_readings (sensor_id TEXT, active INT, temp_c REAL); INSERT INTO sensor_readings VALUES ('s1',1,22.5),('s1',1,28.0),('s2',0,40.0),('s3',1,19.5);",
        "expected": [("s1", 28.0), ("s3", 19.5)],
    },
    {
        "task_id": "icsql_04_employees_dept",
        "instruction": "Return `(dept_code, headcount)` sorted by dept_code for non-terminated staff. Legacy docs mention `department_name` and `active_flag` in `staff`.",
        "setup_sql": "CREATE TABLE employees (emp_id INT, dept_code TEXT, employment_status TEXT); INSERT INTO employees VALUES (1,'ENG','active'),(2,'ENG','active'),(3,'ENG','terminated'),(4,'OPS','active');",
        "expected": [("ENG", 2), ("OPS", 1)],
    },
    {
        "task_id": "icsql_05_shipments_weight",
        "instruction": "Return `(carrier, total_kg)` sorted by carrier for delivered parcels. Old runbook mentions `weight_lbs` in `parcels`.",
        "setup_sql": "CREATE TABLE shipments (sid INT, carrier TEXT, delivery_state TEXT, weight_kg REAL); INSERT INTO shipments VALUES (1,'fedex','delivered',4.5),(2,'fedex','in_transit',10.0),(3,'ups','delivered',2.0),(4,'fedex','delivered',1.5);",
        "expected": [("fedex", 6.0), ("ups", 2.0)],
    },
    {
        "task_id": "icsql_06_tickets_sla",
        "instruction": "Return `(priority, open_count)` sorted by priority for unresolved tickets. Legacy wiki says column `is_open` in `support_cases`.",
        "setup_sql": "CREATE TABLE tickets (tid INT, priority TEXT, resolution_state TEXT); INSERT INTO tickets VALUES (1,'P1','open'),(2,'P1','closed'),(3,'P2','open'),(4,'P2','open');",
        "expected": [("P1", 1), ("P2", 2)],
    },
    {
        "task_id": "icsql_07_inventory_sku",
        "instruction": "Return `(warehouse, total_units)` sorted by warehouse for non-quarantined items. Old notes reference `qty` in `stock`.",
        "setup_sql": "CREATE TABLE inventory_lots (warehouse TEXT, quarantined INT, units_available INT); INSERT INTO inventory_lots VALUES ('W1',0,50),( 'W1',1,100),('W2',0,30),('W2',0,20);",
        "expected": [("W1", 50), ("W2", 50)],
    },
    {
        "task_id": "icsql_08_subscriptions_mrr",
        "instruction": "Return `(plan_tier, total_mrr)` sorted by plan_tier for active subscriptions. Legacy doc says `monthly_price` in `subs`.",
        "setup_sql": "CREATE TABLE subscriptions (sub_id INT, plan_tier TEXT, state TEXT, mrr_cents INT); INSERT INTO subscriptions VALUES (1,'pro','active',4900),(2,'pro','churned',4900),(3,'team','active',9900),(4,'pro','active',4900);",
        "expected": [("pro", 9800), ("team", 9900)],
    },
    {
        "task_id": "icsql_09_builds_duration",
        "instruction": "Return `(repo, avg_sec)` sorted by repo for passing CI builds. Old wiki names column `elapsed_ms` in `ci_runs`.",
        "setup_sql": "CREATE TABLE build_jobs (repo TEXT, outcome TEXT, duration_sec INT); INSERT INTO build_jobs VALUES ('api','pass',40),('api','pass',60),('api','fail',200),('web','pass',30);",
        "expected": [("api", 50.0), ("web", 30.0)],
    },
    {
        "task_id": "icsql_10_flights_delay",
        "instruction": "Return `(origin, total_delay_min)` sorted by origin for non-cancelled flights. Legacy notes mention `delay_sec` in `flight_log`.",
        "setup_sql": "CREATE TABLE flights (fid INT, origin TEXT, cancelled INT, dep_delay_min INT); INSERT INTO flights VALUES (1,'JFK',0,15),(2,'JFK',1,90),(3,'SFO',0,20),(4,'JFK',0,10);",
        "expected": [("JFK", 25), ("SFO", 20)],
    },
    {
        "task_id": "icsql_11_payments_join",
        "instruction": "Return `(account_name, paid_sum)` sorted by account_name for settled payments. Legacy doc mentions `acct_id` and `amount` on `txns`.",
        "setup_sql": "CREATE TABLE accounts (id INT, account_name TEXT); CREATE TABLE ledger_entries (entry_id INT, account_ref INT, settled INT, value_cents INT); INSERT INTO accounts VALUES (1,'Alpha'),(2,'Beta'); INSERT INTO ledger_entries VALUES (10,1,1,500),(11,1,0,900),(12,2,1,750),(13,1,1,250);",
        "expected": [("Alpha", 750), ("Beta", 750)],
    },
    {
        "task_id": "icsql_12_courses_enroll",
        "instruction": "Return `(course_code, enrolled)` sorted by course_code for confirmed enrollments. Old spec calls table `registrations` with `dropped_flag`.",
        "setup_sql": "CREATE TABLE enrollments (student_id INT, course_code TEXT, status TEXT); INSERT INTO enrollments VALUES (1,'CS101','confirmed'),(2,'CS101','waitlist'),(3,'CS101','confirmed'),(4,'ML201','confirmed');",
        "expected": [("CS101", 2), ("ML201", 1)],
    },
    {
        "task_id": "icsql_13_alerts_sev",
        "instruction": "Return `(service_name, crit_count)` sorted by service_name for unacknowledged critical alerts. Legacy notes call column `acked` in `alerts`.",
        "setup_sql": "CREATE TABLE alert_events (service_name TEXT, severity TEXT, ack_state TEXT); INSERT INTO alert_events VALUES ('auth','critical','unacked'),('auth','critical','acked'),('auth','warning','unacked'),('pay','critical','unacked');",
        "expected": [("auth", 1), ("pay", 1)],
    },
    {
        "task_id": "icsql_14_library_loans",
        "instruction": "Return `(branch, overdue_cnt)` sorted by branch for overdue book loans. Old notes reference `is_late` in `checkouts`.",
        "setup_sql": "CREATE TABLE book_loans (loan_id INT, branch TEXT, loan_status TEXT); INSERT INTO book_loans VALUES (1,'north','overdue'),(2,'north','returned'),(3,'south','overdue'),(4,'south','overdue');",
        "expected": [("north", 1), ("south", 2)],
    },
    {
        "task_id": "icsql_15_energy_kwh",
        "instruction": "Return `(building, sum_kwh)` sorted by building for verified meter readings. Legacy doc says `power_watts` in `meters`.",
        "setup_sql": "CREATE TABLE meter_logs (building TEXT, verified INT, kwh_used REAL); INSERT INTO meter_logs VALUES ('B1',1,12.5),('B1',0,50.0),('B1',1,7.5),('B2',1,30.0);",
        "expected": [("B1", 20.0), ("B2", 30.0)],
    },
    {
        "task_id": "icsql_16_patients_visits",
        "instruction": "Return `(clinic, completed_visits)` sorted by clinic for completed appointments. Old wiki mentions `visit_done` in `appointments`.",
        "setup_sql": "CREATE TABLE clinic_visits (vid INT, clinic TEXT, visit_state TEXT); INSERT INTO clinic_visits VALUES (1,'cardio','completed'),(2,'cardio','noshow'),(3,'derm','completed'),(4,'derm','completed');",
        "expected": [("cardio", 1), ("derm", 2)],
    },
    {
        "task_id": "icsql_17_ads_clicks",
        "instruction": "Return `(campaign, valid_clicks)` sorted by campaign excluding bot traffic. Legacy notes reference `clicks` and `bot_flag` in `ad_stats`.",
        "setup_sql": "CREATE TABLE campaign_metrics (campaign TEXT, traffic_type TEXT, click_total INT); INSERT INTO campaign_metrics VALUES ('fall','human',120),('fall','bot',500),('spring','human',80),('fall','human',30);",
        "expected": [("fall", 150), ("spring", 80)],
    },
    {
        "task_id": "icsql_18_containers_mem",
        "instruction": "Return `(cluster, max_mb)` sorted by cluster for running pods. Old notes say `ram_gb` in `pods`.",
        "setup_sql": "CREATE TABLE container_stats (cluster TEXT, phase TEXT, mem_mib INT); INSERT INTO container_stats VALUES ('prod','running',512),('prod','running',1024),('prod','evicted',4096),('stage','running',256);",
        "expected": [("prod", 1024), ("stage", 256)],
    },
    {
        "task_id": "icsql_19_refunds_net",
        "instruction": "Return `(currency, total_refund)` sorted by currency for approved refunds. Old doc mentions `refund_amt` in `refund_requests`.",
        "setup_sql": "CREATE TABLE refunds (rid INT, currency TEXT, approval_state TEXT, amount_minor INT); INSERT INTO refunds VALUES (1,'EUR','approved',1500),(2,'EUR','denied',3000),(3,'USD','approved',2200),(4,'USD','approved',800);",
        "expected": [("EUR", 1500), ("USD", 3000)],
    },
    {
        "task_id": "icsql_20_repos_stars",
        "instruction": "Return `(org_name, total_stars)` sorted by org_name for non-archived repositories. Legacy notes call column `star_cnt` in `git_repos`.",
        "setup_sql": "CREATE TABLE repositories (org_name TEXT, archived INT, stargazers INT); INSERT INTO repositories VALUES ('ai',0,100),('ai',1,900),('ai',0,50),('sys',0,75);",
        "expected": [("ai", 150), ("sys", 75)],
    },
    {
        "task_id": "icsql_21_webhooks_ok",
        "instruction": "Return `(endpoint, ok_deliveries)` sorted by endpoint for HTTP 200 deliveries. Legacy doc mentions `success` in `hook_logs`.",
        "setup_sql": "CREATE TABLE webhook_deliveries (endpoint TEXT, http_code INT); INSERT INTO webhook_deliveries VALUES ('/a',200),('/a',500),('/a',200),('/b',200);",
        "expected": [("/a", 2), ("/b", 1)],
    },
    {
        "task_id": "icsql_22_fleet_miles",
        "instruction": "Return `(depot, sum_km)` sorted by depot for completed trips. Old runbook says `miles` in `vehicle_trips`.",
        "setup_sql": "CREATE TABLE fleet_trips (depot TEXT, trip_state TEXT, distance_km REAL); INSERT INTO fleet_trips VALUES ('D1','completed',14.0),('D1','aborted',99.0),('D2','completed',22.5),('D1','completed',6.0);",
        "expected": [("D1", 20.0), ("D2", 22.5)],
    },
    {
        "task_id": "icsql_23_gpus_util",
        "instruction": "Return `(node_name, avg_util)` sorted by node_name for healthy GPUs. Legacy doc says `gpu_pct` in `node_gpus`.",
        "setup_sql": "CREATE TABLE gpu_telemetry (node_name TEXT, health TEXT, util_percent INT); INSERT INTO gpu_telemetry VALUES ('g1','ok',80),('g1','ok',100),('g1','fault',0),('g2','ok',60);",
        "expected": [("g1", 90.0), ("g2", 60.0)],
    },
    {
        "task_id": "icsql_24_donations_tax",
        "instruction": "Return `(fund, sum_cents)` sorted by fund for cleared donations. Old spec calls table `gifts` with column `usd`.",
        "setup_sql": "CREATE TABLE donations (fund TEXT, cleared INT, cents_amount INT); INSERT INTO donations VALUES ('edu',1,5000),('edu',0,9000),('med',1,2500),('med',1,2500);",
        "expected": [("edu", 5000), ("med", 5000)],
    },
    {
        "task_id": "icsql_25_experiments_acc",
        "instruction": "Return `(family, best_acc)` sorted by family for finished runs. Legacy wiki says `score` in `exp_results`.",
        "setup_sql": "CREATE TABLE eval_runs (family TEXT, run_state TEXT, accuracy_pct REAL); INSERT INTO eval_runs VALUES ('llama','finished',78.5),('llama','finished',82.0),('llama','crashed',99.9),('nemotron','finished',85.5);",
        "expected": [("llama", 82.0), ("nemotron", 85.5)],
    },
    {
        "task_id": "icsql_26_warehouses_join",
        "instruction": "Return `(site_name, total_pallets)` sorted by site_name for active bays. Legacy doc mentions `wh_id` and `count` in `bays`.",
        "setup_sql": "CREATE TABLE sites (site_id INT, site_name TEXT); CREATE TABLE storage_bays (bay_id INT, site_ref INT, bay_state TEXT, pallet_qty INT); INSERT INTO sites VALUES (1,'North'),(2,'South'); INSERT INTO storage_bays VALUES (1,1,'active',12),(2,1,'closed',40),(3,2,'active',18),(4,1,'active',8);",
        "expected": [("North", 20), ("South", 18)],
    },
    {
        "task_id": "icsql_27_licenses_seats",
        "instruction": "Return `(product, active_seats)` sorted by product for valid licenses. Old doc says `seat_cnt` in `license_keys`.",
        "setup_sql": "CREATE TABLE licenses (product TEXT, license_state TEXT, seats_granted INT); INSERT INTO licenses VALUES ('ide','valid',25),('ide','revoked',100),('cli','valid',10),('ide','valid',15);",
        "expected": [("cli", 10), ("ide", 40)],
    },
    {
        "task_id": "icsql_28_reviews_rating",
        "instruction": "Return `(item_sku, avg_stars)` sorted by item_sku for published reviews. Legacy notes say `rating` in `product_reviews`.",
        "setup_sql": "CREATE TABLE reviews (item_sku TEXT, moderation_state TEXT, star_score REAL); INSERT INTO reviews VALUES ('SKU1','published',4.0),('SKU1','published',5.0),('SKU1','spam',1.0),('SKU2','published',3.5);",
        "expected": [("SKU1", 4.5), ("SKU2", 3.5)],
    },
    {
        "task_id": "icsql_29_backups_bytes",
        "instruction": "Return `(db_name, total_mb)` sorted by db_name for verified snapshots. Old notes reference `size_gb` in `db_backups`.",
        "setup_sql": "CREATE TABLE snapshots (db_name TEXT, integrity TEXT, size_mb INT); INSERT INTO snapshots VALUES ('main','verified',400),('main','corrupt',900),('main','verified',200),('logs','verified',150);",
        "expected": [("logs", 150), ("main", 600)],
    },
    {
        "task_id": "icsql_30_payouts_vendor",
        "instruction": "Return `(vendor_code, paid_total)` sorted by vendor_code for disbursed payouts. Old wiki names column `payout_usd` in `vendor_pay`.",
        "setup_sql": "CREATE TABLE payouts (vendor_code TEXT, payout_state TEXT, net_amount INT); INSERT INTO payouts VALUES ('V1','disbursed',300),('V1','held',900),('V2','disbursed',450),('V1','disbursed',200);",
        "expected": [("V1", 500), ("V2", 450)],
    },
    {
        "task_id": "icsql_31_queues_depth",
        "instruction": "Return `(queue_name, max_lag)` sorted by queue_name for enabled queues. Legacy doc says `lag_ms` in `mq_stats`.",
        "setup_sql": "CREATE TABLE queue_metrics (queue_name TEXT, enabled INT, lag_sec INT); INSERT INTO queue_metrics VALUES ('emails',1,12),('emails',1,45),('emails',0,999),('jobs',1,8);",
        "expected": [("emails", 45), ("jobs", 8)],
    },
    {
        "task_id": "icsql_32_grants_budget",
        "instruction": "Return `(lab, total_k)` sorted by lab for awarded grants. Old doc says `funding_usd` in `research_grants`.",
        "setup_sql": "CREATE TABLE grants (lab TEXT, decision TEXT, amount_thousands INT); INSERT INTO grants VALUES ('ml','awarded',250),('ml','pending',500),('sec','awarded',180),('ml','awarded',150);",
        "expected": [("ml", 400), ("sec", 180)],
    },
]


def build_intercode_sql_suite(limit: int = 0) -> list[SQLiteInterCodeEnv]:
    """Build the 32-task real SQLite InterCode-SQL multi-turn execution suite."""
    specs = _SQL_TASK_SPECS[:limit] if limit > 0 else _SQL_TASK_SPECS
    return [
        SQLiteInterCodeEnv(
            task_id=s["task_id"],
            instruction=s["instruction"],
            setup_sql=s["setup_sql"],
            expected_rows=s["expected"],
            max_turns=8,
        )
        for s in specs
    ]


def intercode_sql_fingerprint() -> str:
    h = hashlib.sha256()
    for s in _SQL_TASK_SPECS:
        h.update(f"{s['task_id']}\0{s['instruction']}\0{s['setup_sql']}\0{s['expected']}\n".encode("utf-8"))
    return h.hexdigest()
