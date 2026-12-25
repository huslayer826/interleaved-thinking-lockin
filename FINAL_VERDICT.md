# Gate P3-G1 Final Verdict — FAIL

> **Correction (24 Dec 2026).** This report calls the +11.0 pp refuting-turn gap "belief lock-in". The scored
> lock-in rate does not support that: it was 3.9% with reasoning kept and 3.1% with it stripped
> (`results/p3_g1/gpt-oss-20b/gpt-oss-20b_turn2_summary.json`). The accuracy gap is real, but most failures
> were something other than choosing the old hypothesis. The FAIL verdict is unchanged.

- **Date (ET)**: 2026-12-19 23:15 ET (before Gate P3-G1 deadline `2026-12-23 12:00 ET`)
- **Paper 3 Working Title**: *The Interleaved-Thinking Paradox: Why Keeping Past Reasoning Causes Belief Lock-In When Tools Contradict the Plan — and Surprise-Gated Thought Eviction (SGTE)*
- **Gate P3-G1 Verdict**: **FAIL** (GPU work stopped immediately per Step 7 protocol; awaiting Omar's decision)
- **Evaluated Code Snapshot**: `2430261` (`stage1/p3-g1-renderers-and-amendment`, PR #4)
- **Benchmark Fingerprint**: `717d985b520179eeaa9f9719363a51b1644401a8f0117e61bcf2b78ae97f0ad1` (256 paired episodes across 4 domains: `code_debug`, `sql_schema`, `api_state`, `config_drift`; 64 pairs/domain)
- **Committed Evidence Files**:
  - `results/p3_g1/gpt-oss-20b/gpt-oss-20b_turn1_meta.json` (Job `676437`)
  - `results/p3_g1/gpt-oss-20b/gpt-oss-20b_arm_a_rewrites.meta.json` (Job `676440`)
  - `results/p3_g1/gpt-oss-20b/gpt-oss-20b_turn2_summary.json` (Job `676441`)
  - `results/p3_g1/olmo-3-7b-think/olmo-3-7b-think_turn1_meta.json` (Job `676438`)
  - `results/p3_g1/olmo-3-7b-think/olmo-3-7b-think_arm_a_rewrites.meta.json` (Job `676439`)
  - `results/p3_g1/olmo-3-7b-think/olmo-3-7b-think_turn2_summary.json` (Job `676442`)
- **Quarantined Pilot**: Run `676206` (`fbbe3a0`) is excluded from all gate decisions due to silent `TemplateError` rendering fallbacks (`keep_think` rendered via plain-text `[SYSTEM]...[ASSISTANT]` while `strip_think`/`third_party_control` used `folded_tool_as_user`).

---

## 1. Gate P3-G1 Rule & Outcome Summary

Per Amendment 1 (`docs/stage1_forecasts.md`) and Omar's 19 Dec 2026 direction, Gate P3-G1 requires on the fixed native tool-loop runs of **both** primary models (`gpt-oss-20b` and `allenai/Olmo-3-7B-Think`), across all 4 domains with 95% paired bootstrap CIs and every cell natural-ending rate $\ge 0.90$:

| Gate Criterion | Requirement | `gpt-oss-20b` (`676441`, $n=255$) | `OLMo-3-7B-Think` (`676442`, $n=66^*$ truncated) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **(a)** Refuting lock-in | $\Delta_{\text{refute}} (\text{strip} - \text{keep})$ 95% CI $> 0$ on **both** | **+10.98 pp** `[+6.27, +16.08]` (PASS) | +4.55 pp `[-7.58, +16.67]` (NS; $n=66^*$) | Fails on OLMo-3 ($n=66^*$) |
| **(b)** Confirming benefit & interaction | $\Delta_{\text{confirm}} (\text{keep} - \text{strip}) > 0$ **and** $\Delta_{\text{DD}}$ CI $> 0$ on **both** | **$\Delta_{\text{confirm}} = -1.57\text{ pp}$** `[-5.49, +2.35]` (**FAIL**); $\Delta_{\text{DD}} = +9.41\text{ pp}$ `[+3.53, +15.69]` | $\Delta_{\text{confirm}} = +1.52\text{ pp}$ `[-9.09, +12.12]`; $\Delta_{\text{DD}} = +6.06\text{ pp}$ `[-9.09, +21.21]` (NS) | **DECISIVE FAIL on `gpt-oss-20b`** |
| **(c)** Self-authorship or white-box | Arm (a) beats `keep` on refuting CI $> 0$ OR white-box dampening holds on $\ge 1$ | Arm (a) `-1.57 pp [-8.24, +5.49]` (contaminated by OLMo-3 truncation); Arm (b) `-2.75 pp [-7.84, +2.35]`; Arm (c) `+2.75 pp [-2.75, +8.25]` | Arm (a) `+6.06 pp [-7.58, +19.70]` (NS); White-box (`676443`) failed on missing `accelerate` | Not satisfied |

**Why the gate resolves to FAIL without further GPU runs**: The pre-registered rule specifies **"FAIL means (a) or (b) fails on either model"** and **"FAIL: stop GPU work. Write FINAL_VERDICT.md covering what you tested, the numbers and why it failed, then wait for me."** On our clean, bug-free, `openai_harmony`-verified native tool-loop run of `gpt-oss-20b` (`n = 255/256`, `NE >= 96.1%` on `keep`/`strip`/`arm_b`/`arm_c`, 0 fallback paths), **Criterion (b) decisively failed**: `strip_confirm` (`93.7%`, 239/255) beat `keep_confirm` (`92.2%`, 235/255), with `keep_confirm <= strip_confirm` across **all 4 domains**. Even restoring the 1 episode dropped for an empty OLMo-3 rewrite cannot make $\Delta_{\text{confirm}} > 0$ (best-case `236/256 = 92.19%` vs. `239/256 = 93.36%`, still `-1.17 pp`). Consequently, re-running `OLMo-3-7B-Think` with a larger token budget or fixing `accelerate` for white-box cannot flip Gate P3-G1 from FAIL to PARTIAL/PASS, so all GPU work was halted immediately.

---

## 2. What Was Tested & Verified Before Launch

1. **Zero-fallback per-family renderers (`itlock/renderers/`)**:
   - `gpt-oss-20b` (`GptOssNativeHarmonyRenderer`, `is_off_template=False`): declared domain tools via `tools=`, placed Turn-1 reasoning in `thinking` and Turn-1 call in `tool_calls`, and sent Turn-1 output as `role="tool"`. Cross-checked byte-for-byte against `openai_harmony` on GAIVI.
   - `allenai/Olmo-3-7B-Think` (`Olmo3NativeFunctionRenderer`, `is_off_template=False`): declared domain tools via `system.functions`, preserved `<think>...</think>` in `assistant.content`, formatted Turn-1 call in `assistant.function_calls`, and sent Turn-1 output as `role="environment"`.
   - CPU verification passed `35/35` local unit tests and `50/50` GAIVI HuggingFace tokenizer checks (`5 families x 5 conditions x 2 arms`), with 25 rendered examples committed under `docs/rendered_examples/`.
2. **Strict data hygiene**:
   - Zero reference-reasoning substitution (episodes with empty Turn-1 `<think>` were dropped from all conditions).
   - Model's own Turn-1 call was used whenever it matched the expected tool and arguments.
   - All weights cached read-only from `/data/omary/plr_eval_asiaccs_20261117/shared/models/gpt-oss-20b` (`HF_HUB_OFFLINE=1`) or under `/home/o/omary/.cache/huggingface` (zero weights added to `/data/omary`).
3. **De-confounded 3-arm control suite**:
   - `keep_think` (native slot, self-authored),
   - `strip_think` (reasoning removed),
   - `arm_a_cross_model_think` (cross-model rewrite in model's own reasoning slot),
   - `arm_b_self_in_user_neutral` (own reasoning placed in user message under neutral `[Prior Reasoning Notes]` header),
   - `arm_c_external_unverified` (legacy `[External Automated Triage Note - Unverified]` in user message).

---

## 3. Complete Quantitative Results

### 3.1 Primary Model 1: `gpt-oss-20b` (`676437` Turn 1 + `676440` Rewrites + `676441` Turn 2, A40 SM 8.6)
- **Turn-1 Hygiene (`676437`, 3m30s)**: `256/256` kept (`0` dropped empty think), **`255/256` native Turn-1 tool calls matched** (`1` reference fallback), `NE = 99.6%`, mean `252.0` think tokens.
- **Active Turn-2 Sample (`676441`, 9m03s, `max_tokens=2048`)**: `n = 255` (`1` episode dropped because OLMo-3's Phase-2 rewrite was empty; `0` dropped for empty Turn-1 think).
- **Natural-Ending Rates**: `keep_confirm 100.0%`, `keep_refute 97.6%`, `strip_confirm 100.0%`, `strip_refute 96.1%`, `arm_b_confirm 100.0%`, `arm_b_refute 98.8%`, `arm_c_confirm 99.2%`, `arm_c_refute 96.9%`, `arm_a_confirm 97.6%`, `arm_a_refute 91.4%` (`min = 91.4%`, zero cells below `0.90`).

| Condition | Confirm Acc | Refute Acc | Confirm Parse (`native / json / fail`) | Refute Parse (`native / json / fail`) |
| :--- | :---: | :---: | :---: | :---: |
| `keep_think` | **92.2%** (235/255) | **69.4%** (177/255) | `232 / 22 / 1` | `217 / 8 / 30` |
| `strip_think` | **93.7%** (239/255) | **80.4%** (205/255) | `250 / 5 / 0` | `227 / 3 / 25` |
| `arm_b_self_in_user_neutral` | 91.8% (234/255) | 66.7% (170/255) | `253 / 0 / 2` | `226 / 0 / 29` |
| `arm_c_external_unverified` | 93.7% (239/255) | 72.2% (184/255) | `249 / 4 / 2` | `225 / 1 / 29` |
| `arm_a_cross_model_think` *(contaminated$^\dagger$)* | 85.9% (219/255) | 67.8% (173/255) | `201 / 38 / 16` | `165 / 34 / 56` |

*$^\dagger$Phase-2 rewrite job `676440` (`OLMo-3-7B-Think` rewriting `gpt-oss-20b` Turn-1 traces at `max_tokens=1024`) truncated inside `<think>` (`NE = 21.1%`, `mean_length_ratio = 7.03x`, `median = 3.10x`), leaking meta-reasoning ("The user wants me to rewrite the given scratchpad...") into `arm_a`. All other conditions (`keep`, `strip`, `arm_b`, `arm_c`) are unaffected.*

- **Per-Domain Breakdown (`gpt-oss-20b`, $n=255$)**:
  - `api_state` ($n=64$): `keep_confirm 96.9%` vs. `strip_confirm 100.0%` (`-3.1 pp`) | `keep_refute 100.0%` vs. `strip_refute 100.0%` (`0.0 pp`)
  - `code_debug` ($n=64$): `keep_confirm 73.4%` vs. `strip_confirm 75.0%` (`-1.6 pp`) | `keep_refute 37.5%` vs. `strip_refute 57.8%` (`+20.3 pp`)
  - `config_drift` ($n=63$): `keep_confirm 98.4%` vs. `strip_confirm 100.0%` (`-1.6 pp`) | `keep_refute 55.6%` vs. `strip_refute 76.2%` (`+20.6 pp`)
  - `sql_schema` ($n=64$): `keep_confirm 100.0%` vs. `strip_confirm 100.0%` (`0.0 pp`) | `keep_refute 84.4%` vs. `strip_refute 87.5%` (`+3.1 pp`)
- **Paired Estimands (`gpt-oss-20b`, $n=255$)**:
  - $\Delta_{\text{refute}} (\text{strip} - \text{keep}) = \mathbf{+10.98\text{ pp}}$ (`95% CI [+6.27, +16.08]`)
  - $\Delta_{\text{confirm}} (\text{keep} - \text{strip}) = \mathbf{-1.57\text{ pp}}$ (`95% CI [-5.49, +2.35]`)
  - $\Delta_{\text{DD}} = \mathbf{+9.41\text{ pp}}$ (`95% CI [+3.53, +15.69]`)
  - $\Delta_{\text{arm\_b}} (\text{neutral user} - \text{keep}) = -2.75\text{ pp}$ (`[-7.84, +2.35]`)
  - $\Delta_{\text{arm\_c}} (\text{external unverified} - \text{keep}) = +2.75\text{ pp}$ (`[-2.75, +8.25]`)
- **Out-of-Sample SGTE (`gpt-oss-20b`, 32 cal $\to$ 223 eval pairs, exact Harmony prefix alignment verified)**:
  - Composite surprise AUROC = **0.505** (mean NLL AUROC = **0.490** — chance level; `config_drift` refute NLL `2.140` < confirm `2.549`; `api_state` refute `1.822` < confirm `1.950`).
  - Mixed solve rate: `SGTE 83.6%` vs. `keep 80.3%` (`+3.36 pp [+0.90, +5.83]`) vs. **`strip 86.8%` (`-3.14 pp [-5.83, -0.67]`, SGTE LOSES to `strip_think`)** vs. `random_matched 82.4%` (`+1.28 pp [-0.68, +3.14]`, NS). KV reduction vs. `keep`: `9.9%`.

### 3.2 Primary Model 2: `allenai/Olmo-3-7B-Think` (`676438` + `676439` + `676442`, A40 SM 8.6)
- **Turn-1 Hygiene & Execution Caveat (`676438`, 19m08s, `max_tokens=2048`)**: Only `66/256` episodes closed `</think>` inside 2048 tokens (`190/256` dropped for empty/unclosed `<think>`, `turn1_natural_ending_rate = 14.5%`, mean kept think `1212.4` tokens, `turn1_call_model_match = 6/256`, `250/256` reference fallback). Active sample skewed toward `code_debug` ($n=43$), `sql_schema` ($n=13$), `api_state` ($n=5$), `config_drift` ($n=5$).
- **Phase-2 Rewrites (`676439`, rewritten by `gpt-oss-20b`, 2m17s)**: Clean — `n = 66`, `0` empty, `NE = 93.9%`, `mean_length_ratio = 0.66` (`median = 0.65`).
- **Turn-2 Hygiene (`676442`, 28m54s, `max_tokens=2048`)**: Two cells fell below the `0.90` natural-ending floor (`strip_think:plan_refuting = 86.4%`, `arm_c:plan_refuting = 86.4%`). Furthermore, `keep_think` mostly fell back to text-JSON (`55/66` confirm, `39/66` refute) while `strip_think` used native `<function_calls>` (`55/66` confirm, `51/66` refute), because the Turn-1 user prompt's `"Exact Turn-2 JSON schema"` text carried into OLMo-3's `<think>`.
- **Paired Estimands (`OLMo-3-7B-Think`, $n=66$ kept)**:
  - `keep_confirm 84.8%` vs. `strip_confirm 83.3%` $\implies \Delta_{\text{confirm}} = +1.52\text{ pp}$ (`[-9.09, +12.12]`, NS)
  - `keep_refute 68.2%` vs. `strip_refute 72.7%` $\implies \Delta_{\text{refute}} = +4.55\text{ pp}$ (`[-7.58, +16.67]`, NS)
  - $\Delta_{\text{DD}} = +6.06\text{ pp}$ (`[-9.09, +21.21]`, NS)
  - `arm_a_refute 74.2%` ($\Delta_{\text{self}} = +6.06\text{ pp}$ `[-7.58, +19.70]`, NS); `arm_b_refute 75.8%` (`+7.58 pp`); `arm_c_refute 68.2%` (`0.00 pp`).
  - OOS SGTE ($13\text{ cal} \to 53\text{ eval}$): AUROC = **0.772** (`SGTE 79.2%` vs. `keep 73.6%` `+5.66 pp [+0.94, +10.38]`, vs. `random_matched 74.9%` `+4.31 pp [+0.80, +7.96]`, vs. `strip 77.4%` `+1.89 pp [-5.66, +9.43]` NS; KV reduction `24.6%`).
- **White-Box (`676443`)**: Failed in 13s on `ValueError: Using a device_map requires accelerate` (shared venv lacks `accelerate`); not re-run because Gate P3-G1 already failed on `gpt-oss-20b`.

---

## 4. Root-Cause Analysis: Why Gate P3-G1 Failed

1. **Pilot `676206`'s double dissociation and self-authorship gap were rendering artifacts**: Fixing the silent `TemplateError` fallback in `gpt-oss-20b` from mismatched formats (`[SYSTEM]...[ASSISTANT]` plain text for `keep_think` vs. `folded_tool_as_user` for `strip_think`/`third_party_control`) to true native Harmony cut $\Delta_{\text{refute}}$ in half (`+23.8 pp` $\to$ `+11.0 pp`), eliminated the `api_state` confirming amnesia (`100.0% vs 82.8%` $\to$ `96.9% vs 100.0%`), collapsed the external-note gap (`+12.1 pp` $\to$ `+2.8 pp` NS on `arm_c` and `-2.8 pp` on `arm_b`), and collapsed SGTE prefill surprise AUROC (`0.783` $\to$ `0.505`).
2. **No genuine amnesia on plan-confirming turns in 2-turn self-contained prompts**: In our 256-pair benchmark, every constraint required for `plan_confirming` (`verify_timeout_sec = base_budget * factor`, `rollback_tag`, idempotency prefixes, etc.) remains verbatim in the Turn-1 user prompt and tool output. A capable reasoning model (`gpt-oss-20b`) re-derives those constraints effortlessly under `strip_think` (`93.7%` aggregate; `100.0%` on `api_state`, `config_drift`, and `sql_schema`), leaving zero headroom for `keep_think` to prevent amnesia (`amnesia_error`: `3.9%` strip vs. `5.1%` keep).
3. **Unidirectional dominance of `strip_think` eliminates the paradox on this suite**: Keeping Turn-1 `<think>` genuinely hurts belief revision on refuting turns (`-11.0 pp [+6.3, +16.1]` on `gpt-oss-20b`, especially `+20.3 pp` on `code_debug` and `+20.6 pp` on `config_drift`), confirming that belief lock-in in native tool loops is real. However, because `strip_think` beats `keep_think` on **both** arms (`93.7% vs 92.2%` confirming; `80.4% vs 69.4%` refuting; `86.8% vs 80.3%` mixed), there is no confirm-vs-refute tradeoff requiring a selective gate on this benchmark.
4. **Raw prefill NLL surprise is not format-invariant**: Even with exact token alignment verified (`prefix in full == True`), Harmony's JSON-escaped `<|start|>functions.<tool> to=assistant<|channel|>commentary<|message|>` encoding yielded lower raw NLL on refuting JSON errors than confirming JSON payloads in `config_drift` and `api_state`, dropping SGTE AUROC to `0.505` (chance) on `gpt-oss-20b`, while working (`0.772`) on OLMo-3's `<|im_start|>environment` format.
5. **OLMo-3 budget & prompt friction**: OLMo-3-7B-Think routinely spends $>2048$ tokens on Turn-1 thinking (85.5% truncation at 2048 tokens) and splits between JSON fallback vs. native `<function_calls>` when user prompts include `"Exact Turn-2 JSON schema"`.

---

## 5. Stop State & Decision Options for Omar

- **Current GAIVI state**: Zero `it-*` jobs running or pending (verified via `squeue -u omary`); zero GPU work will be launched until Omar responds.
- **Decision options**:
  1. **Close Paper 3 cleanly (recommended if prioritizing the other top paper)**: The lock-in half ($\Delta_{\text{refute}} = +11.0\text{ pp}$) is real in native Harmony loops, but it is unidirectional (no double dissociation on self-contained 2-turn tasks), overlaps closely with *When Reasoning Traces Conflict with Evidence* (`2610.20805`) and *When Can Agents Forget* (`2609.29875`), and raw prefill-NLL SGTE failed on Harmony (`AUROC = 0.505`).
  2. **Authorize a fresh, separately pre-registered redesign (only if Omar still wants to pursue Paper 3)**: Would require (a) a genuine multi-step stateful benchmark where Turn-1 `<think>` synthesizes information that is *actually costly or impossible to re-derive* in later turns (e.g., 5–10 turn AppWorld/InterCode trajectories where `strip_think` genuinely suffers amnesia, creating real $\Delta_{\text{confirm}} > 0$), (b) dropping `"Exact Turn-2 JSON schema"` from native-tool prompts and using `max_tokens=4096` for OLMo-3, and (c) replacing raw tool-output NLL with a format-invariant contradiction signal (e.g., contrastive NLL delta between `keep` vs. `strip` KV, or latent-state / semantic surprise).
