# Stage-2 Block E3 Results: Behavioral Confound & Mechanism Dissection (`gpt-oss-20b`)

- **Date:** 2026-12-26
- **Branch:** `neurips2027/stage2-offline-harnesses` (PR #8; Stage-1 PR #7 `ca30fcc` untouched)
- **Model:** `openai/gpt-oss-20b` (native Harmony template, non-Qwen)
- **Hardware Disclosure:** NVIDIA L4 24 GB (Google Colab sessions `it-ow-l4-1226m` + `it-ow-l4-1226r7`, `vLLM 0.35.0`, `transformers 5.25.1`; `6.59` compute units total across all 6 studies, `11,959` unique cached generations).
- **Audited Artifact:** `results/stage2/e3_gpt-oss-20b/e3_audited_summary.json` (recomputed directly from raw `.jsonl.gz` transcripts with SHA-256 checksums; all 95% CIs are archetype-clustered paired bootstraps with 10,000 resamples).

---

## Executive Summary (Pre-Registered Predictions P-E3.1 – P-E3.4)

| Study | Pre-Registered Prediction | Outcome | Key Quantitative Finding (95% Cluster-Bootstrap CI) |
|---|---|---|---|
| **E3.1 (`e3_1_swap`)** | **P-E3.1:** Self-authored assistant `<think>` locks in more than matched-length unverified external note | **PASS** | `keep_self - third_party_unverified = +7.06 pp [+1.89, +11.98]`; exact slot effect `keep_self - self_in_user_neutral = +10.00 pp [+4.35, +16.11]` (~45% slot commitment + ~55% content priming `+12.35 [+6.98, +18.29]`) |
| **E3.2 (`e3_2_wait` & `e3_2_effort`)** | **P-E3.2:** Longer pre-contradiction reasoning increases lock-in | **MIXED / NUANCED** | Observational length slope strongly positive (**`+17.11 pp / 1k tok`**, tertiles `19.4% -> 24.9% -> 37.4%`); native effort `low` (`+14.06 pp`) -> `medium` (`+18.2 pp`) -> `high` (`39.5%` conditional on non-truncated submissions, though `80.2%` truncated at 4k cap); causal neutral `"Wait, let me review..."` forcing is flat (`28.8% -> 25.9% -> 27.1%`) |
| **E3.3 (`e3_3_stress` & `e3_3_sampling`)** | **P-E3.3:** Prompt reminder fails under `implicit_authority` (`keep_remind - strip >= +5 pp`), and lock-in holds under stochastic sampling | **STRONG PASS** | Under `implicit_authority`, `keep_remind` completely collapses (`23.96%` lock-in vs `keep` `20.83%`, `strip` `5.21%`; **`keep_remind - strip = +18.75 pp [+12.50, +25.52]`**). Under 3-seed stochastic sampling (`T=0.6, top_p=0.95`), pooled `keep - strip = +23.96 pp [+15.28, +32.64]` (all 3 seeds > 0) |
| **E3.4 (`e3_4_cueswap`)** | **P-E3.4:** Swapping soft/hard live-check labels reverses domain lock-in | **PARTIAL / DIAGNOSTIC** | **`api <-> config` flipped causally:** `api` jumped `25.0% -> 47.9%` (`+22.9 pp`) with soft labels; `config` dropped `35.4% -> 25.0%` (`-10.4 pp`) with `200`/`422`. **`code <-> database` stayed domain-invariant** (`4.2% -> 4.2%` and `39.6% -> 37.5%`), isolating tool-authority priors (`run_unit_tests`) from lexical cue salience |

---

## Detailed Tables

### 1. E3.1: Self-Authorship vs. Slot vs. Content Counterfactual ($n=170$ canonical paired episodes/arm)

All four arms see identical tool calls, tool responses, numbers, and codes; `keep_self`, `self_in_user_neutral`, and `third_party_unverified` contain the **exact same pre-live reasoning text** (1.00× length parity). Agree-arm accuracy is `99.4%–100.0%` with `0.0%` lock-in across all 4 arms.

| Arm (Conflict, $n=170$) | Submitted | Natural EOS | Success (%) | Lock-In (%) | Paired $\Delta$ Lock-In vs. `strip` |
|---|---:|---:|---:|---:|---:|
| `keep_self` (assistant reasoning channel) | 100.0% | 100.0% | 71.18 `[61.3, 80.7]` | 28.82 `[19.3, 38.7]` | `+22.35 [+13.86, +31.21]` |
| `third_party_unverified` (user external note) | 100.0% | 100.0% | 78.24 `[69.7, 86.3]` | 21.76 `[13.7, 30.3]` | `+15.29 [+7.56, +23.39]` |
| `self_in_user_neutral` (user neutral note) | 99.4% | 100.0% | 80.59 `[73.4, 87.3]` | 18.82 `[12.1, 26.0]` | `+12.35 [+6.98, +18.29]` |
| `strip` (prior reasoning removed) | 100.0% | 100.0% | **93.53 `[90.0, 96.6]`** | **6.47 `[3.4, 10.0]`** | — |

- **Assistant-reasoning-slot commitment effect (`keep_self - self_in_user_neutral`):** **`+10.00 pp [+4.35, +16.11]`** (44.7% of total lock-in).
- **Self-authored vs. external unverified triage note (`keep_self - third_party_unverified`):** **`+7.06 pp [+1.89, +11.98]`**.

### 2. E3.3: Reminder Stress Test (`implicit_authority`, $n=192$) & Multi-Seed Stochastic Sampling (`T=0.6`, 3 seeds)

Removing the explicit `"the live check decides"` instruction from the system prompt eliminates the Stage-1 effectiveness of a 1-sentence reminder (`keep_remind`), while stripping prior reasoning preserves `92.7%` conflict accuracy:

| Condition (Conflict) | $n$ | Submitted | Natural EOS | Success (%) | Lock-In (%) | Paired $\Delta$ vs. `strip` |
|---|---:|---:|---:|---:|---:|---:|
| `implicit_authority` / `strip` | 192 | 97.9% | 97.9% | **92.71 `[88.5, 96.4]`** | **5.21 `[2.6, 8.3]`** | — |
| `implicit_authority` / `keep` | 192 | 96.9% | 96.9% | 76.04 `[68.2, 82.8]` | 20.83 `[14.1, 28.1]` | `+15.62 [+9.90, +22.40]` |
| `implicit_authority` / `keep_remind` | 192 | 99.0% | 99.0% | 75.00 `[67.2, 82.3]` | 23.96 `[17.2, 31.8]` | **`+18.75 [+12.50, +25.52]`** |
| Stochastic `T=0.6` pooled (3 seeds) / `strip` | 288 | 99.0% | 100.0% | **87.15 `[83.0, 91.3]`** | **11.81 `[8.0, 15.6]`** | — |
| Stochastic `T=0.6` pooled (3 seeds) / `keep` | 288 | 99.0% | 100.0% | 62.85 `[52.8, 72.6]` | 35.76 `[25.7, 46.2]` | **`+23.96 [+15.28, +32.64]`** |

Per-seed stochastic `keep - strip` lock-in: Seed 0 `+20.83 [+9.38, +34.38]`, Seed 1 `+30.21 [+16.67, +43.75]`, Seed 2 `+20.83 [+8.33, +32.29]` (agree accuracy `98.3%–99.3%`, `0.0%` agree lock-in).

### 3. E3.2: Sunk-Thinking Dose-Response (Native Effort & Neutral `"Wait"` Forcing)

- **Native effort (`visible` conflict, $n=192$/effort):**
  - `low` (`100.0%` EOS, `84.4%–91.7%` submitted, `156` mean pre-live tok): `keep` lock-in `21.35%` vs `strip` `7.29%` (`+14.06 pp [+6.25, +21.88]`).
  - `medium` (Stage-1 baseline, `99.5%` submitted): `keep` `25.5%` vs `strip` `7.3%` (`+18.2 pp [+10.4, +26.0]`).
  - `high` (`19.8%–20.3%` EOS — **`80%` truncated at 4,096 max_tokens**): unconditional `keep - strip = +5.73 pp [+0.52, +11.98]`; conditioned on natural-ending submissions (`n=38`/`39`), lock-in rises to **`39.47%`** under `keep` vs **`10.26%`** under `strip`.
- **Neutral `"Wait"` budget forcing (`k=0, 1, 2`, $n=170$/arm, `98.8%–100.0%` EOS):**
  - Causal `k=0, 1, 2` lock-in is flat (`28.82%` -> `25.88%` -> `27.06%`, all vs `strip` `5.88%`), whereas pooled observational pre-live length ($n=510$) shows a strong positive slope (`+17.11 pp / 1k tok`, Spearman $\rho = +0.162$; tertiles `19.4%` -> `24.9%` -> `37.4%`). Neutral reflective `"Wait"` prompts add hedging without compounding belief commitment, distinguishing organic commitment depth from mere token length.

### 4. E3.4: Causal Lexical Cue-Swap (`code <-> database`, `api <-> config`, $n=192$ conflict)

Overall cue-swapped conflict lock-in (`97.4%–97.9%` submitted, `98.4%–99.0%` EOS): `keep` `28.65%` vs `strip` `8.33%` (**`+20.31 pp [+13.02, +27.60]`**).

| Domain | Original Labels | Original `keep` Lock-In | Swapped Labels | Swapped `keep` Lock-In | Swapped `keep - strip` |
|---|---|---:|---|---:|---:|
| `api` | `200` / `422` | 25.0% | `in_range` / `out_of_range` | **47.92%** (`+22.9 pp`) | `+33.33 [+14.58, +52.08]` |
| `config` | `in_range` / `out_of_range` | 35.4% | `200` / `422` | **25.00%** (`-10.4 pp`) | `+12.50 [0.00, +25.00]` |
| `code` | `pass` / `assertion_error` | 4.2% | `consistent` / `inconsistent` | 4.17% (`0.0 pp`) | `+4.17 [0.00, +10.42]` |
| `database` | `consistent` / `inconsistent` | 39.6% | `pass` / `assertion_error` | 37.50% (`-2.1 pp`) | `+31.25 [+18.75, +43.75]` |
