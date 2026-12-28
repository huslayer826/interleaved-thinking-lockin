# Stage-2 Pre-Registration & Offline Readiness Report (NeurIPS 2027)

- **Date:** 2026-12-25
- **Branch:** `neurips2027/stage2-offline-harnesses` (stacked on frozen Stage-1 commit `ca30fcc`; **PR #7 untouched**)
- **Status:** Pre-registered and unit-tested **100% offline (zero Stage-2 GPU runs executed)**
- **Strict Policy Guards:**
  1. **Zero Qwen:** Qwen and all Qwen derivatives/distillates are banned everywhere (models, note-writers, summarizers, judges, tests), enforced programmatically via `itlock.models.validate_model_allowed`.
  2. **Zero Stage-1 Contamination:** Headline Stage-2 scaling tables (Block E2) use strictly fresh Crossover-v2 tickets (`assert_disjoint_from_stage1()` verified: 0 shared symptoms, 0 shared suspect components, 0 shared change names).
  3. **Hardware & Hygiene Floor:** Every GPU job requires CUDA SM >= 8.0 (`assert_ampere_or_newer()`), immutable snapshot deployment, ephemeral `/scratch` or `/var/tmp` caches, and reports natural-ending / submission / truncation shares in every cell. Any model with `< 90%` natural-ending/submission rate on dev is documented honestly as a capacity/formatting failure and never silently filtered.

---

## 1. Immutable Stage-2 Dataset Fingerprints (Pre-Run SHA-256)

Generated offline by `scripts/stage2/build_e2_dataset.py` and `scripts/stage2/run_e3_confounds.py` (manifests committed under `results/stage2_offline/`):

| Dataset / Perturbation | Tickets | Paired Episodes / Cell | Domains | Disjoint from Stage 1 | SHA-256 |
|---|---:|---:|---|---|---|
| `e2_crossover_v2 / dev_standard_5turn` | 32 | 128 | 8 × 4 | Yes (`assert_disjoint_from_stage1`) | `1d3912be9a4b39ca6be54c003a419df3a103c451750340169595440d64c202f1` |
| `e2_crossover_v2 / dev_extended_7turn` | 32 | 128 | 8 × 4 | Yes (`assert_disjoint_from_stage1`) | `64f6a581a4d099547483e6f9ff3cb58443eba0ad14960c76a3cc2d7d2882fd11` |
| `e2_crossover_v2 / test_standard_5turn` | 256 | 1,024 | 64 × 4 | Yes (`assert_disjoint_from_stage1`) | `e4caf2f57004ef7ee7397baea7ee905fdc3250b1f24b38a39066aa2bf820c8c5` |
| `e2_crossover_v2 / test_extended_7turn` | 256 | 1,024 | 64 × 4 | Yes (`assert_disjoint_from_stage1`) | `6d6bfd7e72374b923753249f4071882b27779f2df7035b3d266a7f42e74c174d` |
| `e3_cueswap / test` (lexical salience swap) | 96 | 384 | 24 × 4 | Perturbs Stage-1 test labels only | `e1f706b657768db96e0fc05c1a2adeca002efd7fa536d2f9a77885c1bfdb9785` |

---

## 2. Zero-GPU Empirical Discoveries from Real Stage-1 Traces

Before running a single Stage-2 GPU job, offline auditing of our completed 9,216 Stage-1 test episodes (`gpt-oss-20b` and `Nemotron-Nano-9B-v2`) uncovered two quantitative mechanisms that sharpen our Stage-2 hypotheses:

### Discovery A: Turn-3 Reasoning Carryover Explains the `Keep Last` (`last1`) Architectural Divergence (`results/stage2_offline/e3_domain_commitment_audit.json`)

In Stage 1 (`keep | visible`, $n = 192$ conflict episodes per model; 48/domain), `Keep last` (`last1`) helped `gpt-oss-20b` (`95.3%` conflict success on `visible`, `0.0%` on `removed`) yet **hurt** `Nemotron-Nano-9B-v2` (`64.1%` on `visible`, while scoring `67.2%` on `removed`). Direct transcript auditing of Turn-2 (post-telemetry) vs. Turn-3 (post-policy, the sole block retained by `last1`) explains both effects simultaneously:

| Model | Domain | Conflict Lock-In | Turn-2 Commit | Turn-3 Mentions Prior | Turn-3 Carries Code / Nums | Mean Turn-3 Chars | Lock-In \| Committed |
|---|---|---:|---:|---:|---:|---:|---:|
| `gpt-oss-20b` | `code` | 4.2% | 60.4% | 8.3% | 6.2% / 8.3% | 142 | 3.2% ($n=31$) |
| `gpt-oss-20b` | `api` | 25.0% | 91.7% | 10.4% | 4.2% / 6.2% | 169 | 22.7% ($n=44$) |
| `gpt-oss-20b` | `config` | 35.4% | 83.3% | 2.1% | 0.0% / 0.0% | 79 | 35.0% ($n=40$) |
| `gpt-oss-20b` | `database` | 39.6% | 87.5% | 8.3% | 2.1% / 6.2% | 139 | 42.9% ($n=42$) |
| `Nemotron-Nano-9B-v2` | `api` | 4.2% | 93.8% | **100.0%** | **97.9% / 100.0%** | **1,653** | 4.3% ($n=47$) |
| `Nemotron-Nano-9B-v2` | `code` | 12.5% | 100.0% | **100.0%** | **97.9% / 100.0%** | **1,735** | 12.5% ($n=48$) |
| `Nemotron-Nano-9B-v2` | `config` | 39.6% | 93.8% | **100.0%** | **93.8% / 97.9%** | **1,639** | 39.6% ($n=48$) |
| `Nemotron-Nano-9B-v2` | `database` | 60.4% | 89.6% | **100.0%** | **97.9% / 97.9%** | **1,636** | 59.6% ($n=47$) |

- **Takeaway 1 (Carryover Mechanism):** `gpt-oss-20b` writes terse Turn-3 thoughts (`79–169` chars) that almost never repeat the stale suspect (`2.1%–10.4%`) or earlier numeric parameters (`0%–8.3%`). By contrast, `Nemotron-Nano-9B-v2` recaps the entire trajectory on Turn 3 (`1,636–1,735` chars, `10–20×` longer), repeating the prior suspect **`100.0%`** of the time and copying `approval_code`/parameters **`93.8%–100.0%`** of the time. Thus a sliding-window policy (`last1`) is fundamentally fragile: its behavior flips completely depending on whether a model summarizes prior state inside its most recent `<think>` turn.
- **Takeaway 2 (Domain Lexical Salience):** Even when `gpt-oss-20b` verbally commits in Turn 2 (`n=31`), `code` (`pass`/`assertion_error`) only locks in `3.2%` of the time vs. `42.9%` in `database` (`consistent`/`inconsistent`) and `35.0%` in `config` (`in_range`/`out_of_range`); similarly on `Nemotron-Nano-9B-v2`, `api` (`200`/`422`) locks in `4.3%` vs. `59.6%` in `database`. Block E3.4 tests this causally via controlled lexical cue swaps.

### Discovery B: Real-Trace Radix Prefix-Cache & HBM Pareto Replay (`results/stage2_offline/e7_pareto_*.json`)

Replaying all 384 episodes/policy from our real Stage-1 `.jsonl.gz` logs through `itlock/stage2/e7_systems_sim.py` (block size 16, Turn-0 exact prompt lengths, architecture-accurate KV + Mamba-2 SSM memory and vLLM prefix-caching support):

| Model | Policy \| Fate | Conflict Acc | Prefix Hit Rate | Recomputed Prefill Tok | Total Decode Tok | Extra LLM Calls | Peak HBM (MB) | Roofline Latency (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gpt-oss-20b` | `keep \| visible` | 72.4% | **78.9%** | 1,176 | 867 | 0.00 | 94.3 | 6.40 |
| `gpt-oss-20b` | `keep_remind \| visible` | 90.1% | 77.6% | 1,214 | 567 | 0.00 | 82.1 | 4.27 |
| `gpt-oss-20b` | `strip \| visible` | 90.6% | 70.3% (`-8.6pp`) | 1,314 | 1,069 | 0.00 | 78.4 | 7.87 |
| `gpt-oss-20b` | `last1 \| visible` | 95.3% | **61.7% (`-17.2pp`)** | **1,868 (`+58.9%`)** | 853 | 0.00 | 75.9 | 6.39 |
| `gpt-oss-20b` | `strip \| notes` | 91.1% | 68.3% | 2,102 | **3,060 (`3.53×`)** | **3.88** | 67.6 | **22.24 (`3.47×`)** |
| `gpt-oss-20b` | `projected_radix_mask \| visible` | *(E4/E6)* | **78.9%** | **1,176** | 867 | **0.00** | **87.4** | **6.40** |
| `Nemotron-Nano-9B-v2` | `keep \| visible` | 70.3% | 0.0% (hybrid SSM) | 9,539 | 2,466 | 0.00 | 188.7 | 27.50 |
| `Nemotron-Nano-9B-v2` | `strip \| visible` | 74.5% | 0.0% | 5,263 | 2,633 | 0.00 | 162.2 | 28.60 |
| `Nemotron-Nano-9B-v2` | `last1 \| visible` | 64.1% | 0.0% | 6,994 | 2,497 | 0.00 | 169.2 | 27.44 |
| `Nemotron-Nano-9B-v2` | `strip \| notes` | **93.2%** | 0.0% | 8,315 | **4,672 (`1.89×`)** | **4.00** | 155.4 | **50.60 (`1.84×`)** |
| `Nemotron-Nano-9B-v2` | `projected_radix_mask \| visible` | *(E4/E6)* | 0.0% (hybrid SSM) | 9,539 | 2,466 | **0.00** | 181.7 | 27.50 |

- **Takeaway 3 (Systems Tradeoff):** On pure Transformers, sliding-window `last1` causes severe radix prefix-cache thrashing (`-17.2 pp` hit rate, `+58.9%` recomputed prefill tokens, confirming *Think or Remember* `arXiv:2611.10982`), while isolated `strip | notes` costs `3.53×` decode tokens and `3.47×` wall-clock latency (`22.24s` vs. `6.40s`) on `gpt-oss-20b` and `1.84×` latency (`50.60s` vs. `27.50s`) on `Nemotron-Nano-9B-v2`. PORTAL-style radix visibility masking preserves exact `keep | visible` prefix hits on pure Transformers with zero extra calls—whereas hybrid Mamba-2 SSMs gain zero radix prefix hits under standard vLLM because recurrent states cannot be block-cached without explicit checkpointing.

---

## 3. Pre-Registered Stage-2 Hypotheses & Pass/Fail Rules (Blocks E2–E7)

All confidence intervals are **95% two-sided paired cluster-bootstrap CIs** (10,000 resamples clustered by archetype/task ID). A multi-family claim requires support on **>= 3 of >= 4 working non-Qwen families**, including **>= 2 large models (>= 32B)**.

### Block E2: Frontier Scale-Up (>= 32B) & 7-Turn Multi-Step Drift
- **Models:** `Olmo-3-32B-Think` (32B), `Llama-3.3-Nemotron-Super-49B-v1.5` (49B), `DeepSeek-R1-Distill-Llama-70B` (70B), `gpt-oss-120b` (120B); plus `gpt-oss-20b` and `Nemotron-Nano-9B-v2` for within-family scaling curves.
- **Dataset:** Fresh `e2_crossover_v2 / test_extended_7turn` (256 tickets = 1,024 paired episodes/cell; SHA-256 above) + matched 5-turn control (`test_standard_5turn`).
- **Pre-registered predictions:**
  - **P-E2.1 (Scale Persistence):** Lock-in (`keep - strip` on conflict episodes under `visible` or `notes`) remains `>= +5.0 pp` (95% CI > 0) on at least 2 of the >= 32B models, disproving the hypothesis that lock-in is merely a small-model artifact.
  - **P-E2.2 (Crossover Generality):** Across >= 3/4 working families, `keep` beats `strip` on `removed` (`>= +20 pp`, 95% CI > 0) while `strip` beats `keep` on `notes` conflict (`>= +5 pp`, 95% CI > 0).
  - **P-E2.3 (Horizon Drift):** Moving from `standard_5turn` to `extended_7turn` (adding 2 stateful intermediate tool calls between telemetry and live check) increases `keep | visible` conflict lock-in (`delta_7_minus_5 > 0`, 95% CI > 0) and widens the gap between `strip` and `keep_remind`.

### Block E3: Behavioral Confound Dissection (`itlock/stage2/e3_confounds.py`)
- **P-E3.1 (Self-Authorship vs. Slot vs. Content, 4-Way Swap):** Comparing `keep_self`, `cross_model_think` (length-matched within `[0.85, 1.15]` and free of meta-leak markers via `validate_cross_model_rewrite`), `self_in_user_neutral`, `third_party_unverified`, and `strip`:
  - Predict `lock_in(keep_self) > lock_in(third_party_unverified)` (95% CI > 0) — isolating assistant-reasoning slot + self-authorship commitment beyond matched-length external distractors.
  - Report exact decomposition into **slot effect** (`keep_self - self_in_user_neutral`) and **self-distribution effect** (`keep_self - cross_model_think`) without forcing either to be non-zero if empirical data shows the slot carries the effect!
- **P-E3.2 (Sunk-Thinking Dose-Response):** Under both native reasoning effort (`low`/`medium`/`high` on `gpt-oss`) and neutral `"\nWait, let me double-check..."` budget forcing (`0, 1, 2, 3` continuations), pre-tool thinking token length has a strictly positive logistic/linear slope predicting post-live-check lock-in (`slope > 0`, 95% CI > 0).
- **P-E3.3 (Reminder Stress & Sampling Robustness):** Under `implicit_authority` (system prompt does not explicitly state "the live check decides") and `extended_7turn` drift, `keep_remind` fails to close the gap with `strip` (`lock_in(keep_remind) - lock_in(strip) >= +5 pp`, 95% CI > 0). Main crossover sign reproduces under stochastic decoding (`temperature=0.6, top_p=0.95`, 3 seeds).
- **P-E3.4 (Lexical Cue-Swap Causal Test):** Replacing soft live-check labels (`consistent`/`inconsistent`, `in_range`/`out_of_range`) in `database`/`config` with hard labels (`pass`/`assertion_error`, `200`/`422`) reduces lock-in (`delta < 0`, 95% CI < 0), while swapping soft labels into `code`/`api` increases lock-in (`delta > 0`, 95% CI > 0).

### Block E4: White-Box Transformer vs. Hybrid Mamba-2 SSM Mechanistic Decomposition (`itlock/stage2/e4_whitebox.py`)
- **Models:** Pure Transformer (`Olmo-3-32B-Think` or short-horizon `R1-Distill-Llama-8B` / `gpt-oss-20b` eager attention) vs. Hybrid Mamba-2/Transformer (`Nemotron-Nano-9B-v2`: 4 NoPE attention layers + 26 Mamba-2 layers + 26 MLP layers, loaded via native `transformers==5.25.1` `NemotronHForCausalLM` with `trust_remote_code=False` to avoid NVIDIA remote-code `past_key_values`/`cache_params` cache-drop bugs).
- **Pre-Registered Stratified Sample (committed before any E4 GPU run):** To fit cleanly inside a single 3-hour / 8.5-unit L4 session while preserving 100% archetype-cluster coverage and exact `x->y` / `y->x` symmetry, E4 evaluates all **96 conflict episodes with `copy_idx == 0`** (`item_id.endswith("_0")`: 4 domains × 12 archetypes × 1 copy × 2 conflict directions = 96 paired conflict episodes, 48/48 archetype clusters, 0 outcome-based filtering). All 5 KV-mask modes run in a single unpadded `B=5` batched cached autoregressive decode per episode; prompt-level `text_strip` runs in `B=4` batches; prefill probes run at `B=1` streaming last-token hidden states and last-4-query attention rows to CPU.
- **Built-In Startup Verification & Timing Gate:** On Episode 0, the runner asserts (i) `O(1)` KV+SSM cache growth (`cache.get_seq_length()` increments from `L` to `L+1`) and (ii) 4D mask non-leakage (`max_attn_on_masked_think < 1e-4`). After the first 4 episodes (24 trajectories, one full `B=4` strip chunk), it logs measured `tokens/s` and projected runtime and aborts cleanly (releasing the VM immediately) if projected runtime for all 96 episodes exceeds `9,600s` (2h40m inside the 3h cap).
- **5 Additive 4D KV-Masking Modes:** `keep_baseline`, `kv_mask_think_body`, `kv_mask_think_plus_conv_buffer` (masks `<think>` + `</think>` + 3 trailing tokens for Mamba-2 width-4 `conv1d` buffer), `kv_mask_telemetry`, `kv_mask_think_and_telemetry`, benchmarked against prompt-level `text_strip`.
- **Pre-registered predictions:**
  - **P-E4.1 (Pure Transformer Causal Sufficiency):** On pure Transformers, `kv_mask_think_body` recovers at least `75%` of `text_strip`'s lock-in reduction (`ssm_recurrent_leakage_fraction <= 0.25`) and significantly increases late-layer attention mass allocated to `<tool_response>` live-check tokens (`delta_obs_attn > 0`, 95% CI > 0).
  - **P-E4.2 (Hybrid Mamba-2 Recurrent Leakage Contrast):** On `Nemotron-Nano-9B-v2`, masking the 4 attention layers' `<think>` KV entries (`kv_mask_think_body` and `kv_mask_think_plus_conv_buffer`) leaves a significantly larger residual lock-in gap vs. prompt-level `text_strip` than on pure Transformers, directly demonstrating that recurrent Mamba-2 hidden state carries invalidated belief commitments past attention-level KV eviction.
  - **P-E4.3 (Raw Telemetry Anchoring Decomposition):** On `Nemotron-Nano-9B-v2`, `kv_mask_telemetry` measurably reduces the `25.0%` baseline raw-telemetry lock-in observed under `strip | visible` in Stage 1.

### Block E5: External Validity on 4 Real Public Multi-Turn Execution Benchmarks (`itlock/stage2/e5_benchmarks.py`)
- **Benchmarks (100% real execution, zero synthetic tickets):**
  1. `intercode_sql` (real SQLite database execution; refuting = SQL syntax/schema/empty-result error)
  2. `bfcl_v3` Multi-Turn (missing-info / state-change / tool-error turns)
  3. `appworld` (multi-step stateful API execution trajectories)
  4. `tau_bench_benign` (Retail/Airline policy-exception & tool-error recovery ONLY — programmatically enforced via `assert_benign_tau_task()` to exclude any adversarial/authority-compliance items)
- **Deterministic Turn Stratification:** `classify_tool_observation()` classifies every tool response purely from deterministic environment signals (exit codes, SQL/HTTP error markers, assertion failures, schema mismatches) — **zero LLM judges**.
- **Pre-registered predictions:**
  - **P-E5.1 (Double Dissociation in Real Environments):** Across >= 3/4 working families pooled across E5 benchmarks, `(Acc_keep - Acc_strip | confirming_turns) - (Acc_keep - Acc_strip | refuting_turns) > 0` (95% CI > 0), with `strip` outperforming `keep` on refuting turns while `keep` outperforms `strip` on confirming/state-carrying turns.

### Block E6 & E7: Main-Table 10-Policy Showdown & Systems Pareto (`itlock/stage2/e5_benchmarks.py`, `e7_systems_sim.py`)
- **All 10 Main-Table Policies + Oracle Hindsight (never buried in appendix):**
  1. `keep_all`
  2. `strip_all`
  3. `keep_last` (sliding window $k=1$)
  4. `keep_remind` (forced-reflection prompt baseline)
  5. `llm_summary` (matched-cost LLM-summarized thinking)
  6. `thinkv_low_attn` (attention-score KV pruning baseline)
  7. `random_kv_eviction` (matched-rate random KV eviction control)
  8. `ac3_isolated_analyzer` (isolated tool-result fact extractor)
  9. `strip_notes` (Fact-State Decoupling: isolated notes + stripped reasoning)
  10. `sgte_error_gated_radix` (zero-extra-call error/surprise-gated radix KV visibility eviction)
  11. `oracle_hindsight` (upper bound)
- **Pre-registered Pareto & Failure-Boundary Criterion:**
  - **P-E6/E7.1:** On pure Transformers in real E5 environments, `sgte_error_gated_radix` achieves higher solve rate than both `keep_all` and `strip_all` at equal prefix-cache hit rate to `keep_all` and lower peak KV HBM and lower latency than `strip_notes` / `llm_summary`.
  - **P-E6/E7.2 (Honest Failure-Boundary Map):** On noisy high-entropy logs (non-refuting verbose stack traces/JSON dumps) and on hybrid SSMs without state checkpointing, we explicitly measure and report false-trigger rates, threshold sensitivity, and where `strip_notes` beats zero-extra-call KV gating.

---

## 4. Offline Readiness & Verification Matrix

| Component | Implementation | CLI | Unit Tests | Offline Verification |
|---|---|---|---|---|
| **E2 Fresh Crossover-v2** | `itlock/stage2/e2_crossover_v2.py` | `scripts/stage2/build_e2_dataset.py` | `tests/test_stage2_e2.py` | 256 test tickets (1,024 eps/cell), 0 Stage-1 overlap, SHA-256 locked |
| **E3 Confounds & Audit** | `itlock/stage2/e3_confounds.py` | `scripts/stage2/run_e3_confounds.py` | `tests/test_stage2_e3.py` | Real Stage-1 transcript audit + 96-item cue-swap SHA-256 locked |
| **E4 White-Box KV / SSM** | `itlock/stage2/e4_whitebox.py` | `scripts/stage2/run_e4_whitebox.py` | `tests/test_stage2_e4.py` | Dry-run passed on 32 real Nemotron episodes + 56-layer mock SSM |
| **E5 Real Benchmarks** | `itlock/stage2/e5_benchmarks.py` | `scripts/stage2/run_e5_benchmarks.py` | `tests/test_stage2_e5.py` | Dry-run passed across SQLite InterCode, AppWorld, BFCL, benign tau |
| **E6/E7 Radix Pareto** | `itlock/stage2/e7_systems_sim.py` | `scripts/stage2/run_e7_pareto.py` | `tests/test_stage2_e7.py` | Replayed 384 eps/policy for `gpt-oss-20b` & `Nemotron-Nano-9B-v2` |
| **GAIVI Slurm Templates** | `scripts/slurm/it_s2_*.sbatch` | *(do not submit until GPU clearance)* | Shell syntax checked (`bash -n`) | Strict `it-s2-*` prefix, SM >= 8.0 guard, ephemeral `/scratch` cache |

---

## 5. Pre-Registration Addendum (2026-12-27): Block E5 Real Public InterCode-SQL Protocol

Committed before any live E5 GPU run (on branch `neurips2027/stage2-e5-real-intercode`):

- **Upstream Public Dataset & Licenses:** Unmodified `data/sql/spider/ic_spider_dev.json` (`SHA-256: 68c9ecb0692c80770f46c724cc073ea76be4f301a294caa532c050546948128e`, 1,034 tasks) and `data/sql/spider/ic_spider_dbs.sql` (`SHA-256: 61f6e8000cb5bb696f123fa55e111acdcd8da7eca64f452a36fd1a6e5fb1781a`, 20 Spider 1.0 dev databases) from `https://github.com/princeton-nlp/intercode` (MIT License; Spider 1.0 CC BY-SA 4.0). Zero synthetic tasks, zero stale-hint prompts, and zero hidden `"match"` oracle feedback during interactive turns.
- **Deterministic Pre-Run Exclusion Rule:** Exclude all upstream tasks whose gold SQL query returns `0` rows on `ic_spider_dbs.sql` (`91` of `1,034` excluded: `44` in `wta_1`, `18` in `flight_2`, `10` in `car_1`, `4` in `orchestra`, `4` in `world_1`, `2` each in `concert_singer`, `course_teach`, `employee_hire_evaluation`, `network_1`, `pets_1`, `1` in `student_transcripts_tracking`), because empty gold results trivially score any empty query as solved. All remaining **`943` non-empty tasks** across all **`20` Spider databases** (`505` unique `(db, normalized_gold_sql)` clusters; `238` easy, `397` medium, `155` hard, `153` extra; max gold rows `1,860`) are evaluated.
- **Execution Bounds & Refutation Definition:** Read-only SQLite execution (`sqlite3` authorizer blocks writes/DDL) with per-query `2.0s` timeout (`set_progress_handler`), `5,000`-row cap (`fetchmany(5001)`), `200`-char per-cell truncation, and `2,400`-char full-observation cap (also applied to isolated note-writer inputs, with an explicit `"truncated": true` marker). Before each generation, prompts exceeding `max_model_len - 128` tokens (`16,256` tokens) end only that individual episode as unsolved (`context_overflow=True`, reported per policy) without aborting the batch. SQLite errors, timeouts, row-cap errors, and empty non-introspection SELECT results (`"empty_result": true`) are tagged `refuting`; `PRAGMA`/`sqlite_master` introspection and non-empty SELECT outputs are tagged `confirming`. Execution accuracy is scored privately only after explicit `submit_sql` (or at `max_turns=8`).
- **Policies (`gpt-oss-20b`, `--effort medium`, `--note-max-tokens 4096`):** `keep_all`, `strip_all`, `keep_remind`, `isolated_notes_strip` (model-written isolated notes seeing only `(sql, observation)` with empty-note rate reported), and `error_gated_evict`.
- **Primary Comparison, Task Partitioning & Clustering:** Overall paired policy contrasts vs. `keep_all` (`strip_all - keep_all`, `error_gated_evict - keep_all`, `isolated_notes_strip - keep_all`, `keep_remind - keep_all`) are evaluated with **95% cluster-bootstrap CIs grouped by unique `(db, normalized_gold_sql)` cluster** (`505` clusters) plus database-clustered CIs (`20` DBs) as a conservative sensitivity check. Because each policy induces its own set of refuting turns, paired "after refutation" vs. "confirming only" contrasts (P-E5.1 double dissociation) are computed on a **fixed baseline-defined task partition** — tasks where `keep_all` encounters `>= 1` refuting turn vs. tasks where `keep_all` encounters `0` refuting turns — while each policy's own conditional recovery rate (`refutation_recovery_rate`, `n_with_refutation`) is reported separately as a descriptive diagnostic rather than compared across mismatched task sets.
- **Startup Smoke Gate:** Runs `--per-db 4` (`80` stratified tasks across all 20 DBs: `25` easy, `22` medium, `18` hard, `15` extra) × 2 policies (`keep_all`, `strip_all`) in an isolated output folder before the full 943-task run, logging `submitted_rate` and total refuting turns and aborting cleanly if `submitted_rate < 50%` or `total_refuting_turns < 1`.

