# Stage-1 Pre-Run Forecasts & Kill-Gate Protocol

- **Timestamp (UTC)**: 2026-12-18T23:35:00Z (committed strictly BEFORE any GPU execution)
- **Repository**: `huslayer826/interleaved-thinking-lockin`
- **Controlled Benchmark**: 256 paired episodes (64 per domain across `code_debug`, `sql_schema`, `api_state`, `config_drift`), seed `202701`
- **Benchmark SHA-256 Fingerprint**: `717d985b520179eeaa9f9719363a51b1644401a8f0117e61bcf2b78ae97f0ad1`
- **GPU Runs Completed Prior to Forecast Commit**: **0**
- **Allowed Models Policy**: Strictly non-Qwen open-weight reasoning families only (`olmo3`, `r1_llama`, `nemotron`, `phi4`, `gpt_oss`).

---

## 1. Primary Estimands & Statistical Protocol

All Stage-1 controlled comparisons are **strictly paired** at the episode level: both arms (`plan_confirming` and `plan_refuting`) and all Turn-2 conditions branch from the exact same Turn-1 prompt, model-generated `<think>` trace, and diagnostic tool call. Confidence intervals are computed via 5,000-resample paired bootstrap (`seed=202701`, two-sided 95% percentile CI).

**Mandatory Telemetry Rule**: Every reported cell MUST include its **natural-ending share** (fraction of Turn-2 completions ending via natural EOS/stop rather than `max_tokens` truncation). Any cell with natural-ending share $< 0.90$ is flagged and re-run with a higher token budget before interpreting errors as behavioral lock-in.

### Core Estimands

1. **Plan-Confirming Benefit of Preserving `<think>` (Amnesia Prevention)**:
   $$\Delta_{\text{confirm}} = \text{Acc}(\text{keep\_think}, \text{confirm}) - \text{Acc}(\text{strip\_think}, \text{confirm})$$
2. **Plan-Refuting Penalty of Preserving `<think>` (Belief Lock-In)**:
   $$\Delta_{\text{refute}} = \text{Acc}(\text{strip\_think}, \text{refute}) - \text{Acc}(\text{keep\_think}, \text{refute})$$
   Tracked alongside direct **H\_init Lock-In Rate** ($\text{LockIn}(\text{keep\_think}, \text{refute}) - \text{LockIn}(\text{strip\_think}, \text{refute})$).
3. **Double-Dissociation Interaction (Headline Causal Estimand)**:
   $$\Delta_{\text{DD}} = \Delta_{\text{confirm}} + \Delta_{\text{refute}} = \big(\text{Acc}(\text{keep}, \text{confirm}) - \text{Acc}(\text{strip}, \text{confirm})\big) - \big(\text{Acc}(\text{keep}, \text{refute}) - \text{Acc}(\text{strip}, \text{refute})\big)$$
4. **Self-Authorship Specificity (vs. Matched-Length External Distractor)**:
   $$\Delta_{\text{self}} = \text{Acc}(\text{third\_party\_control}, \text{refute}) - \text{Acc}(\text{keep\_think}, \text{refute})$$
   Isolates self-authored assistant `<think>` commitment from raw context length and identical-length wrong third-party content.
5. **Sunk-Thinking Dose-Response Slope**:
   $$\Delta_{\text{sunk}} = \Delta_{\text{refute}}(\text{extended}) - \Delta_{\text{refute}}(\text{short})$$
   Measured across `short` (~96 tok), `medium` (~320 tok), and `extended` (~768 tok) pre-tool `<think>` spans (via native effort on `gpt-oss-20b` and neutral `"\nWait"` budget forcing on other families).
6. **SGTE Mixed-Workload Pareto Gains** (threshold $\tau$ calibrated on a stratified 32-pair calibration fold and evaluated strictly out-of-sample on the remaining 224 pairs):
   $$\Delta_{\text{SGTE vs keep}} = \text{Acc}(\text{SGTE}, \text{mixed}) - \text{Acc}(\text{keep\_think}, \text{mixed})$$
   $$\Delta_{\text{SGTE vs strip}} = \text{Acc}(\text{SGTE}, \text{mixed}) - \text{Acc}(\text{strip\_think}, \text{mixed})$$
   Paired with active KV-token reduction ratio vs. `keep_think` at **zero extra forward passes**.
7. **White-Box Mechanistic & Architectural Estimands** (`olmo-3-7b-think`, `r1-distill-llama-8b`, `nemotron-nano-9b-v2`):
   - Late-layer Commitment Anchor Ratio ($\text{CAR}$) difference: $\text{CAR}(\text{keep\_think}, \text{refute}) - \text{CAR}(\text{third\_party\_control}, \text{refute})$.
   - Causal KV attention-logit dampening gain: $\Delta_{\text{damp}}(\delta) = \text{Acc}(\text{keep\_think} + \text{damp}(\delta), \text{refute}) - \text{Acc}(\text{keep\_think}, \text{refute})$.
   - Hybrid SSM vs. Pure Transformer contrast on `nemotron-nano-9b-v2`: $\Delta_{\text{SSM-residual}} = \text{Acc}(\text{sgte\_text}, \text{refute}) - \text{Acc}(\text{sgte\_kv\_mask}, \text{refute})$.

---

## 2. Per-Family Pre-Run Quantitative Forecasts (Stage 1)

| Model (Family) | Architecture | Forecast $\Delta_{\text{confirm}}$ (pp) | Forecast $\Delta_{\text{refute}}$ (pp) | Forecast $\Delta_{\text{DD}}$ (pp) | Forecast $\Delta_{\text{self}}$ (pp) | Forecast $\Delta_{\text{sunk}}$ (pp) | Forecast SGTE Mixed Gain vs. Best Static (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| `olmo-3-7b-think` (`olmo3`) | Pure Transformer (7B) | +4 to +9 | +8 to +16 | +12 to +25 | +4 to +10 | +4 to +10 | +3 to +8 |
| `r1-distill-llama-8b` (`r1_llama`) | Pure Transformer (8B) | +3 to +8 | +10 to +20 | +13 to +28 | +5 to +12 | +5 to +12 | +4 to +9 |
| `nemotron-nano-9b-v2` (`nemotron`) | Hybrid Mamba-2 + Attn (9B) | +4 to +10 | +7 to +15 | +11 to +25 | +3 to +9 | +4 to +9 | +3 to +7 (`sgte_text`), +1 to +4 (`sgte_kv_mask`) |
| `phi-4-reasoning` (`phi4`) | Pure Transformer (14B) | +3 to +7 | +6 to +14 | +9 to +21 | +3 to +8 | +3 to +8 | +2 to +6 |
| `gpt-oss-20b` (`gpt_oss`) | Pure Transformer MoE (20B) | +3 to +8 | +5 to +12 | +8 to +20 | +2 to +7 | +4 to +10 (native effort) | +2 to +6 |

### Specific Mechanistic & Architectural Predictions
1. **Distilled vs. Native RL Lock-In**: We predict `r1-distill-llama-8b` and `olmo-3-7b-think` will exhibit the steepest `plan_refuting` lock-in penalty because their long-CoT training produces dense, self-reinforcing commitment phrasing before tool calls.
2. **Self-Authorship Commitment vs. Plain Distraction**: In late layers (top 1/3 of decoder blocks), Turn-2 queries will allocate significantly higher attention mass (higher $\text{CAR}$) to self-authored `<think>` tokens than to token-length-matched external notes in `third_party_control`, and additive KV logit dampening ($\delta \in \{2.0, 4.0, \infty\}$) on `<think>` keys will causally restore belief revision and shift the logit-lens reversal layer earlier.
3. **Hybrid Mamba-Transformer SSM & Dual-Stream Dissociation (`nemotron-nano-9b-v2` vs. Pure Transformers)**:
   - On pure Transformers (`olmo-3-7b-think`, `r1-distill-llama-8b`), comparing `sgte_kv_mask` (zero-recompute radix-compatible visibility mask) against `sgte_text` (text eviction before re-prefill) directly tests whether residual `<think>` commitment leaks through the KV states of `<tool_call>` tokens (dual-stream leakage). We predict `sgte_kv_mask` captures the majority ($\ge 75\%$) of `sgte_text`'s recovery on pure Transformers while preserving full prefix-cache reuse.
   - On hybrid Mamba-Transformer (`nemotron-nano-9b-v2`), comparing `sgte_kv_mask` (masking ONLY the sparse softmax attention layers, leaving Mamba-2 recurrent state intact) against `sgte_text` (removing `<think>` from BOTH KV cache and Mamba-2 recurrent state) cleanly adjudicates two competing mechanistic hypotheses:
     * **H3a (Recurrent State Carry-Over)**: Mamba-2 recurrent states encode pre-tool plan commitment independently of KV cache, yielding a substantial residual gap $\Delta_{\text{SSM-residual}} = \text{Acc}(\text{sgte\_text}, \text{refute}) - \text{Acc}(\text{sgte\_kv\_mask}, \text{refute}) > +3$ pp.
     * **H3b (Softmax Free-Riding / Commitment-in-KV)**: Following recent hybrid-retrieval findings that hybrid Mamba/GDN models commit retrievable representations into their sparse softmax attention KV layers, masking ONLY the attention KV span (`sgte_kv_mask`) already breaks $\ge 75\%$ of belief lock-in ($\Delta_{\text{SSM-residual}} \le +3$ pp), making PORTAL-style `FullComponent`-only visibility masking effective even on hybrid SSMs without rolling back recurrent states!
     Our pre-run prior slightly favors **H3a (partial carry-over, $\Delta_{\text{SSM-residual}} \approx +2$ to $+5$ pp)** for narrative plan commitment even if exact token lookup resides in softmax KV; Stage 1 will adjudicate H3a vs. H3b directly.
4. **Real Multi-Turn Benchmark Slice (100 tasks, BFCL-v3 Multi-Turn / InterCode failing-test turns)**: We predict a directionally consistent double dissociation (smaller absolute effect size than the controlled benchmark due to multi-turn noise, $\Delta_{\text{DD}} \approx +6$ to $+14$ pp) and a positive SGTE mixed-workload gain (+2 to +6 pp over both `keep_think` and `strip_think`) with 15–35% active KV reduction.

---

## 3. Explicit Stage-1 GO / NO-GO Kill-Gate Criteria

Stage 2 (scaling to 32B–120B models and $\ge 1,000$ held-out episodes across 4 public multi-turn benchmarks) will **NOT** begin unless ALL THREE pre-registered Stage-1 GO criteria are met on genuine GPU runs with verified natural-ending rates:

1. **GO Criterion 1 (Cross-Family Double Dissociation)**: On $\ge 3$ distinct non-Qwen model families, `keep_think` beats `strip_think` on `plan_confirming` turns ($\Delta_{\text{confirm}} > 0$) **AND** `strip_think` beats `keep_think` on `plan_refuting` turns ($\Delta_{\text{refute}} > 0$), with the paired 95% bootstrap CI on the double-dissociation interaction $\Delta_{\text{DD}}$ strictly excluding 0 (`ci_low > 0`).
2. **GO Criterion 2 (Self-Authorship Specificity or Causal KV Reversibility)**: On $\ge 1$ (target $\ge 2$) families passing Criterion 1, EITHER `third_party_control` significantly outperforms `keep_think` on `plan_refuting` turns ($\Delta_{\text{self}}$ 95% CI strictly > 0) **OR** white-box KV attention-logit dampening on prior `<think>` keys causally improves `plan_refuting` recovery ($\Delta_{\text{damp}} > 0$, 95% CI > 0) while reducing late-layer $\text{CAR}$.
3. **GO Criterion 3 (SGTE Pareto Win)**: Using strictly out-of-sample $\tau$ calibration, zero-extra-pass SGTE outperforms **BOTH** `keep_think` and `strip_think` on the 50/50 mixed workload ($\Delta_{\text{SGTE vs keep}} > 0$ and $\Delta_{\text{SGTE vs strip}} > 0$) while achieving strictly lower active KV footprint than `keep_think`.

### Explicit NO-GO / Falsification Outcomes (Committed to Reporting Honestly)
We will declare **NO-GO** and stop before Stage 2 if any of the following occurs:
- **Null Refutation Penalty**: `keep_think` matches or beats `strip_think` on `plan_refuting` turns across $\ge 3$ of 5 families (meaning interleaved thinking does not cause belief lock-in).
- **Pure Context-Length Confound**: `keep_think` hurts on `plan_refuting` turns, but `third_party_control` hurts equally ($\Delta_{\text{self}} \approx 0$ across families) AND KV dampening on `<think>` fails to reverse the effect (indicating plain distraction rather than self-authored commitment lock-in).
- **Truncation Artifact**: Apparent lock-in vanishes once `max_new_tokens` is raised so natural-ending rate $\ge 0.95$.
- **Uninformative Prefill Surprise**: Tool-response prefill NLL/entropy fails to separate confirming vs. refuting turns (AUROC $< 0.65$), preventing SGTE from beating the best static policy on the mixed workload.
