# Crossover results

Scored by the rules in `crossover_predictions.md`, frozen at `fc97cfe` before any test ticket was run. All numbers come from `results/crossover/summary.json`; `scripts/audit_paper.py` independently recomputes all 240 cell rates from the raw `.jsonl.gz` episodes with 0 mismatches.

## Cross-model summary (held-out test split, 96 tickets / 4,608 episodes per model)

| | Prediction | `gpt-oss-20b` (L4, native) | `Nemotron-Nano-9B-v2` (L4+A100, off-template) |
|---|---|---|---|
| **H1** | Keeping reasoning adds lock-in, results visible | **+18.2 [+10.4, +26.0]** (PASS, >5 pp) | +4.2 [-3.6, +12.5] (NS; see note below) |
| **H2a** | Transplant shifts target accuracy under agree (< 0) | **-18.6 [-24.2, -13.2]** (PASS) | **-9.8 [-13.6, -6.1]** (PASS) |
| **H2b** | Transplant shifts target accuracy under conflict (> 0) | **+22.3 [+15.6, +29.5]** (PASS) | **+17.1 [+12.0, +22.6]** (PASS) |
| **H3** | Keeping reasoning adds recall, results removed | **+87.0 [+81.0, +92.2]** (PASS, partly by design) | **+93.5 [+89.3, +97.1]** (PASS, partly by design) |
| **H4** | Stripping beats keeping once notes hold the facts | **+10.2 [+5.7, +14.8]** (PASS) | **+4.7 [+0.8, +8.6]** (PASS; conflict **+9.9 [+3.1, +17.2]**) |
| **H5a** | Strip + notes beats keep + removed | **+17.2 [+9.6, +25.0]** (PASS) | **+7.3 [+1.8, +12.8]** (PASS) |
| **H5b** | Strip + notes beats strip + removed | **+94.0 [+90.1, +97.4]** (PASS) | **+95.3 [+91.4, +98.4]** (PASS) |

**Generality status (pre-registered 3-of-4 rule):** Not yet general across 3 families. Two pre-registered models (`gpt-oss-20b` and `Nemotron-Nano-9B-v2`) completed the full test split cleanly; the other two pre-registered models (`Olmo-3-7B-Think` and `Phi-4-reasoning`) and one post-registration replacement (`DeepSeek-R1-Distill-Llama-8B`) failed the development check with 0% submission rate in `keep` under greedy `max_tokens=4096` (details below).

---

## Model 1: `gpt-oss-20b` (24 December 2026)

4,608 episodes + 1,024 transplants + 706 surprise pairs. Colab L4, vLLM 0.35.0, greedy, medium effort, 4,096 tokens/turn.

Success in percent:

| Reasoning | Visible, agree | Visible, conflict | Removed, agree | Removed, conflict | Notes, agree | Notes, conflict |
|---|---|---|---|---|---|---|
| Keep all | 97.9 | 72.4 | **86.5** | 67.2 | 96.9 | 70.8 |
| Strip all | 97.9 | 90.6 | 0.0 | 0.0 | 96.9 | 91.1 |
| Keep last | 97.9 | **95.3** | 0.0 | 0.0 | 96.9 | **94.8** |
| Keep + reminder | **100.0** | 90.1 | 85.4 | **76.6** | **100.0** | 84.4 |

Secondary findings on `gpt-oss-20b`:
- **Reminder vs. stripping:** With visible results, a one-sentence reminder ties stripping (`-0.5 [-7.3, +6.2]` on conflict success). With notes, it leaves more lock-in than stripping (`+8.9 [+1.0, +17.7]`).
- **Keep last (`last1`):** Highest conflict success under visible (`95.3%`) and notes (`94.8%`), but `0.0%` when old results are removed.
- **By domain (lock-in `keep - strip`, visible):** database `+33.3 [+16.7, +50.0]`, config `+27.1 [+10.4, +43.8]`, API `+10.4 [-4.2, +25.0]`, code `+2.1 [0.0, +6.2]`.
- **Hygiene:** Notes complete in `96.4%` (384 cases); `88.9%` transplant-eligible; `strip | removed` ran out of turns in `95.8%` of episodes.
- **Surprise:** Cross-ticket AUROC is weak (`0.58` keep, `0.50` strip), but on the exact same live-check text NLL is higher under conflict `90.7%` of the time with reasoning kept vs. `48.8%` stripped.

---

## Model 2: `Nemotron-Nano-9B-v2` (25 December 2026)

4,608 episodes + 1,148 transplants + 766 surprise pairs. Hybrid Mamba-2/Transformer (4 NoPE attention layers + 26 Mamba-2 layers). Colab L4 (first 3,264 cached generations) resumed on Colab A100-SXM4-40GB, vLLM 0.35.0, greedy, 4,096 tokens/turn, off-template.

Success in percent:

| Reasoning | Visible, agree | Visible, conflict | Removed, agree | Removed, conflict | Notes, agree | Notes, conflict |
|---|---|---|---|---|---|---|
| Keep all | **99.5** | 70.3 | **92.7** | **83.3** | 97.9 | 83.3 |
| Strip all | **99.5** | 74.5 | 0.0 | 0.0 | 97.4 | **93.2** |
| Keep last | **99.5** | 64.1 | 76.6 | 67.2 | 99.0 | 82.8 |
| Keep + reminder | 98.4 | **76.6** | 86.5 | 80.7 | **99.5** | 85.4 |

Key contrasts with `gpt-oss-20b`:
- **Why H1 was NS under visible results (`+4.2 [-3.6, +12.5]`):** With raw telemetry visible, `Nemotron-Nano-9B-v2` locked in `29.2%` of conflict episodes under `keep` and still locked in `25.0%` even under `strip` because the raw telemetry text itself re-induced the stale belief. Replacing raw telemetry with fact-only notes eliminated telemetry-driven lock-in: `strip | notes` lock-in dropped from `25.0%` to **`4.2%`**, revealing a clear reasoning-driven lock-in gap (`keep - strip` under notes: **`+12.0 [+6.2, +18.8]`** lock-in, **`-9.9 [-17.2, -3.1]`** conflict success).
- **`Strip + notes` beats even `Strip + visible`:** Overall success for `strip + notes` (`95.3%`; conflict `93.2%`) beats `strip + visible` (`87.0%`; `+8.3 [+3.4, +13.0]`) and `keep + visible` (`84.9%`), because stripping both reasoning and raw telemetry removes both sources of stale belief while keeping every numeric fact.
- **Causal transplant is strong in every fate:** Pooled `transplant - keep` on target accuracy is `-9.8 [-13.6, -6.1]` under agree and `+17.1 [+12.0, +22.6]` under conflict (`+26.0 [+18.8, +33.3]` when visible, lifting conflict accuracy from `70.3%` to `96.4%`).
- **`Keep last` fails on Nemotron:** Unlike `gpt-oss-20b`, `last1` loses to `strip` by `-10.4 pp` on both visible (`64.1%` vs. `74.5%`) and notes (`82.8%` vs. `93.2%`) conflict episodes because Nemotron restates its prior suspect in Turn 3's reasoning.
- **Reminder loses to stripping under notes:** `keep_remind` leaves `+9.4 [+4.2, +15.1]` more lock-in and `-7.8 [-14.6, -0.5]` lower conflict success than `strip` under notes.
- **Hygiene:** `99.5%–100.0%` submission rate across all 24 cells (`0.0%` steps-out, `<= 1.0%` truncation); `99.7%` transplant-eligible; `97.1%` note completeness (384 notes).
- **Surprise:** Cross-ticket AUROC is again weak (`0.57` keep, `0.53` strip), while same-text conflict NLL wins `91.1%` (`keep|visible`), `86.5%` (`strip|visible`), `74.0%` (`keep|notes`), and `57.8%` (`strip|notes`).

---

## Models that failed the development check (0% test runs executed)

All three models below were evaluated on the 4-ticket development check (`--split dev --limit 1 --policies keep strip`, greedy, 4,096 tokens/turn) before touching the test split, and archived under `results/raw/crossover/`:

1. **`Olmo-3-7B-Think`** (pre-registered, native template, L4, `--max-model-len 10240`): `0.0%` submissions across all 12 cells; `100.0%` truncated at 4,096 tokens on Turn 0 (`11/12` never closed `</think>`; `1/12` closed `</think>` without emitting `<function_calls>`). A 1-prompt probe adding Ai2's explicit `<function_calls>` system instruction also truncated at `length` without a call.
2. **`Phi-4-reasoning`** (pre-registered, off-template, A100-40GB, `--max-model-len 16384`): `0.0%` submissions across all 12 cells; `100.0%` truncated at 4,096 tokens on Turn 0 due to greedy decoding repetition loops inside `<think>` ("We need to simulate the process...").
3. **`DeepSeek-R1-Distill-Llama-8B`** (post-registration exploratory replacement, off-template, L4, `--max-model-len 10240`): `0.0%` truncation (stopped cleanly in ~425–655 tokens/turn), but `0.0%` submissions in all `keep` cells (`100.0%` `no_call` by Turn 2–3, omitting `</think>` before JSON tool calls or writing symbolic formulas like `(base_weight + delta_offset)` in arguments).

These three failures show a practical boundary: only models explicitly post-trained for multi-turn tool loops (`gpt-oss-20b`, `Nemotron-Nano-9B-v2`) reliably complete the 5-turn protocol under greedy decoding; scaling to larger tool-trained open reasoning families (`Olmo-3-32B-Think`, `Llama-3.3-Nemotron-Super-49B-v1.5`, `gpt-oss-120b`) is the next required step (see `docs/strong_accept_experiment_plan.md`).
