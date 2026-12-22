# Pre-Registration: ICLR 2027 Workshop Study (AIF @ ICLR 2027)

- **Timestamp (ET)**: 2026-12-22 18:15 ET (committed BEFORE launching any Colab A100/L4 GPU run)
- **Target Venue**: **AIF @ ICLR 2027** (*AI Forgetting: The Intentional and Unintentional Sides of Knowledge Evolution*, deadline ~Feb 1, 2027 AoE, non-archival, 4-page main text + unlimited references & appendices)
- **Compute Lane**: Colab `owner` lane ONLY (`A100` 40GB / `L4` 24GB ONLY; ZERO GAIVI usage; cap `<= 120` units, `200`-unit balance floor; ZERO Qwen/Qwen derivatives)
- **Working Title**: *When Should Tool-Using Agents Forget Their Thoughts? Belief Lock-In, Multi-Turn Amnesia, and Contrastive-Surprise Eviction*

---

## 1. Scientific Scope & Honest Framing Commitment

Our prior Stage-1 Gate P3-G1 (`FINAL_VERDICT.md`, `gpt-oss-20b` native Harmony run `676441`, $n=255$) proved two clean empirical facts while exposing three harness/design flaws:
1. **Verified real effect**: Preserving self-authored Turn-1 `<think>` inside a native Harmony tool loop causally degrades belief revision on refuting tool outputs ($\Delta_{\text{refute}} = +10.98\text{ pp}$, 95% CI `[+6.27, +16.08]`, reaching `+20.3 pp` on `code_debug` and `+20.6 pp` on `config_drift`).
2. **Verified null / negative findings**:
   - On 2-turn self-contained prompts, `strip_think` suffered zero amnesia ($\Delta_{\text{confirm}} = -1.57\text{ pp}$ `[-5.49, +2.35]`), so `strip_think` dominated `keep_think` on both arms (`86.8%` vs `80.3%`).
   - Raw prefill-NLL surprise (`SGTE-Raw`) collapsed to chance on native Harmony (`AUROC = 0.505`) because JSON-escaped surface entropy overwhelmed semantic contradiction.
3. **Harness flaws fixed before running**:
   - `OLMo-3-7B-Think`: raised `max_tokens=4096` (fixing 85.5% Turn-1 truncation at 2048) and stripped the conflicting `"Exact Turn-2 JSON schema"` suffix inside `Olmo3Renderer` so `keep` and `strip` both use native `<function_calls>`.
   - `arm_a` cross-model rewrites: raised `max_tokens=4096`, fixed implicit-open unclosed-`<think>` parsing (`prompt_prefills_think`), and added strict rejection of truncated/meta-commentary rewrites.
   - `run_stage1_whitebox.py`: removed `device_map="auto"` dependency on `accelerate` (clean `.to("cuda")` in `bfloat16`) and added layer-wise attention mass telemetry.

We commit to **honest outcome-neutral framing** across all three pillars below:
- If genuine multi-turn amnesia ($\Delta_{\text{confirm}} > 0$) emerges on our 5-turn stateful horizon benchmark alongside refuting lock-in ($\Delta_{\text{refute}} > 0$), we report the full **long-horizon double dissociation** and benchmark **Contrastive-Surprise Gated Thought Eviction (`CS-GTE`)**.
- If unconditional forgetting (`strip_all`) *still* matches or beats `keep_all` even at 5 turns, we report that clean empirical law honestly—characterizing *when* intentional reasoning-trace forgetting is strictly beneficial across architectures and horizons.

---

## 2. Three Pre-Registered Experimental Pillars

### Pillar 1 — Clean 4-Family Cross-Architecture Quantification (2-Turn Controlled Suite, 256 pairs)
- **Models (4 distinct non-Qwen open reasoning families, all fitting Colab A100 40GB)**:
  1. `openai/gpt-oss-20b` (Primary native Harmony tool loop; clean `n=255` baseline from `676441` + fresh uncontaminated `arm_a` + Contrastive Surprise `CS-GTE` evaluation)
  2. `allenai/Olmo-3-7B-Think` (Primary native `<functions>`/`<function_calls>`/`environment` tool loop, `max_tokens=4096`, stripped conflicting JSON hint)
  3. `nvidia/NVIDIA-Nemotron-Nano-9B-v2` (Secondary off-template, **hybrid Mamba-2 + Transformer SSM**)
  4. `microsoft/Phi-4-reasoning` (Secondary off-template, **14B dense Transformer**)
- **Primary Estimands (95% paired bootstrap CIs, 10,000 resamples, all 4 domains included, `NE >= 0.90` in every cell)**:
  - $\Delta_{\text{refute}} = \text{Acc}(\text{strip}) - \text{Acc}(\text{keep})$ on `plan_refuting`
  - $\Delta_{\text{confirm}} = \text{Acc}(\text{keep}) - \text{Acc}(\text{strip})$ on `plan_confirming`
  - $\Delta_{\text{DD}} = \Delta_{\text{confirm}} + \Delta_{\text{refute}}$
  - Clean 3-arm attribution on `plan_refuting`: $\Delta_{\text{self}} = \text{Acc}(\text{arm\_a}) - \text{Acc}(\text{keep})$, $\Delta_{\text{arm\_b}}$, $\Delta_{\text{arm\_c}}$
  - Out-of-sample contradiction detection AUROC: **Raw Prefill NLL (`SGTE-Raw`)** vs. **Contrastive Surprise (`CS-GTE`: $\Delta S = \text{NLL}_{\text{keep}} - \text{NLL}_{\text{strip}}$)**!
- **Pre-Run Forecast (Pillar 1)**:
  - $\Delta_{\text{refute}} > 0$ (CI excluding 0) on $\ge 3/4$ families, strongest on `gpt-oss-20b` (`+11 pp`) and dense Transformers (`OLMo-3`, `Phi-4`), potentially attenuated or structurally distinct on hybrid SSM (`Nemotron-Nano-9B-v2`).
  - `CS-GTE` AUROC strictly beats `SGTE-Raw` AUROC on native Harmony (`gpt-oss-20b`: predicting `CS-GTE AUROC >= 0.70` vs `SGTE-Raw 0.505`) because subtracting `NLL_strip` cancels JSON surface entropy.

### Pillar 2 — Genuine 5-Turn Stateful Horizon Test (128 paired episodes, 4 domains)
- **Benchmark**: `build_multiturn_stateful_benchmark(per_domain=32, seed=202702)` — 3 progressive noisy-table diagnostic hops (`inspect_topology` $\to$ `trace_telemetry` $\to$ `audit_policy`) dispersing `base_weight`, `delta_offset`, `audit_code`, and `tier_mult`/`tier_pad` across 22 noisy records before Turn-4 live verification branches into `plan_confirming` vs `plan_refuting` and Turn-5 remediation.
- **Policies Evaluated on Identical Episodes**: `keep_all`, `strip_all`, `last_1` (sliding window), `branch_strip`, plus OOS selective forgetting (`SGTE-Raw`, `CS-GTE`, Matched-KV Random, Oracle).
- **Models**: Run on both primary native-template families (`gpt-oss-20b`, `allenai/Olmo-3-7B-Think`) and $\ge 1$ secondary family (`nvidia/NVIDIA-Nemotron-Nano-9B-v2`, budget permitting `microsoft/Phi-4-reasoning`).
- **Pre-Run Forecast (Pillar 2)**:
  - Accumulating 3–4 turns of `<think>` amplifies refuting lock-in ($\Delta_{\text{refute}}^{\text{5-turn}} \ge \Delta_{\text{refute}}^{\text{2-turn}}$) while increasing prompt KV tokens by `35–60%`.
  - If `strip_all` exhibits multi-hop parameter amnesia (`amnesia_error(strip_all) > amnesia_error(keep_all)`), then $\Delta_{\text{confirm}}^{\text{5-turn}} > 0$ and `CS-GTE` beats both `keep_all` and `strip_all` (or `last_1`) on mixed accuracy; if `strip_all` still matches `keep_all` on confirming turns, we document the horizon-invariance of intentional thought forgetting honestly.

### Pillar 3 — White-Box Mechanistic & Causal KV Intervention (Colab A100)
- **Models**: `allenai/Olmo-3-7B-Think` (pure Transformer) and, if `mamba_ssm`/eager attention supports cleanly, `nvidia/NVIDIA-Nemotron-Nano-9B-v2` (hybrid SSM), $n=64$ refuting episodes (`16/domain`).
- **Measurements**:
  - Layer-wise attention mass to retained `<think>` vs `<tool_response>` and late-layer Commitment-Anchor Ratio (`CAR`) for `keep_think` vs `arm_a_cross_model_think`.
  - Causal interventions: attention-logit dampening ($\delta \in \{2.0, 4.0\}$), KV visibility mask (`kv_mask_body`, `kv_mask_plus_buf3`) vs full text stripping (`strip_text`), and final-layer logit-lens belief log-odds (`H_alt` vs `H_init`).
