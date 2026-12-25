# End-to-End Strong-Accept Experiment Plan (NeurIPS 2027)

- **Updated:** 2026-12-25
- **Target:** NeurIPS 2027 Main Track Strong Accept (freeze by 15 April 2027)
- **Strict model policy:** Zero Qwen or Qwen derivatives/distillates anywhere (models, note-writers, summarizers, judges). All GPU runs require compute capability >= 8.0 (Ampere+). Every cell reports natural-ending / submission / truncation shares and paired cluster-bootstrap 95% CIs.

## Reviewer Objections to Close

Based on `docs/novelty_audit.md` (including the 2026-12-24 addendum covering Wang et al. `2609.29875` and Li et al. `2610.20805`) and our completed 2-family crossover results (`docs/crossover_results.md`):

1. **Multi-family & frontier-scale generality:** Two working families done (`gpt-oss-20b`, `Nemotron-Nano-9B-v2`); `Olmo-3-7B-Think`, `Phi-4-reasoning`, and `R1-Distill-Llama-8B` failed greedy 5-turn tool calling on dev. Need >= 4 working non-Qwen families including >= 2 large models (>= 32B).
2. **External validity beyond synthetic tickets:** Add 4 real multi-turn execution benchmarks (BFCL-v3 Multi-Turn, InterCode/SWE-bench-Lite, AppWorld, benign $\tau$-bench).
3. **Reminder & telemetry confounds:** On `gpt-oss-20b` visible results, a 1-sentence reminder ties stripping (`-0.5 pp`), while on `Nemotron-Nano-9B-v2`, raw visible telemetry itself induces `25.0%` lock-in even when reasoning is stripped (dropping to `4.2%` under `strip + notes`). Need systematic stress tests separating reasoning lock-in, raw-telemetry anchoring, and prompt reminders.
4. **Domain heterogeneity:** Explain why lock-in varies strongly across domains (`database`/`config` vs. `code`/`api`).
5. **Mechanistic & cross-architecture proof:** White-box attention, logit-lens, and KV visibility-masking vs. prompt eviction comparing pure Transformers vs. hybrid Mamba-2/Transformer (`Nemotron-Nano-9B-v2`, 4 NoPE attention layers + 26 Mamba-2 layers).
6. **Algorithmic & systems Pareto win:** Raw cross-ticket NLL surprise failed (`AUROC 0.57–0.58`), even though same-text conflict NLL rose `90.7%–91.1%` of the time with reasoning kept. Benchmark fact-state decoupling (`Strip + Notes`, `Keep-Last + Notes`) and calibrated epistemic gating head-to-head against all strongest baselines in the main table, with end-to-end HBM, latency, and prefix-cache hit rate profiling.

## Experiment Blocks (E1–E8)

| Block | Scope | Models (All Non-Qwen) | Scale | Status |
|---|---|---|---|---|
| **E1** | Frozen 3x4x2 Crossover + Causal Transplant | `gpt-oss-20b` (done), `Nemotron-Nano-9B-v2` (done); `Olmo-3-7B-Think`, `Phi-4-reasoning`, `R1-Distill-Llama-8B` (dev failures documented) | 96 test tickets, 4,608 eps/model | 2 working models done & audited (240/240 rates, 0 mismatches) |
| **E2** | Frontier Scale-Up (>=32B) on Fresh Crossover-v2 | `Olmo-3-32B-Think`, `Llama-3.3-Nemotron-Super-49B-v1.5`, `DeepSeek-R1-Distill-Llama-70B`, `gpt-oss-120b` (>=2 required, target 3–4) | 256 fresh held-out tickets (128 pairs, 0 Stage-1 overlap), 6–8 turn horizon | Planned (GAIVI 2–4x A40/A100) |
| **E3** | Behavioral Confound & Mechanism Dissection | Working families from E1/E2 | (a) 4-way self-authorship vs. slot vs. content swap; (b) sunk-thinking length sweep (`low`/`medium`/`high` effort + neutral `"Wait"` budget forcing); (c) reminder stress test under implicit contradictions & multi-step drift; (d) domain cue ablation | Planned |
| **E4** | White-Box Attention, KV Masking & Hybrid-SSM Ablation | Pure Transformer (`Olmo-3-32B-Think` or short-turn `R1-Distill-Llama-8B`) vs. Hybrid SSM (`Nemotron-Nano-9B-v2`) | 128–192 paired conflict/agree episodes/model; 3-way Nemotron ablation: `<think>` KV mask vs. `<think> + </think> + 3-tok conv1d` buffer KV mask vs. prompt-level `text_strip` | Hooks stubbed in `itlock/whitebox/hf_hooks.py` |
| **E5** | Real Public Multi-Turn Execution Benchmarks | >=4 families including >=2 >=32B | BFCL-v3 Multi-Turn (400–800 tasks), InterCode / SWE-bench-Lite (150–300 tasks), AppWorld (168 tasks), benign $\tau$-bench (Retail/Airline) | BFCL harness in `itlock/benchmark/bfcl_multiturn.py` |
| **E6** | Main-Table 10-Policy Showdown | Same >=4 families on E2 + E5 | `Keep all`, `Strip all`, `Keep last`, `Keep + reminder`, `LLM-summarized thinking`, `ThinKV / Think-Clearly low-attention pruning`, `Matched-rate random KV eviction`, `AC3-style isolated analyzer`, **Ours (`Fact-State Decoupling` + calibrated / probe / deterministic error-gated KV eviction)**, `Oracle hindsight` | Planned |
| **E7** | Systems & Prefix-Cache Pareto Profiling | `gpt-oss-20b`, `Nemotron-Nano-9B-v2`, >=1 >=32B model | Real vLLM/SGLang traces + `itlock/sgte/radix_sim.py`: solve rate vs. peak KV HBM, TTFT/end-to-end latency, prefix-cache hit rate (PORTAL/Leyline-compatible visibility masking vs. text eviction) | Simulator in `itlock/sgte/radix_sim.py` |
| **E8** | Failure-Boundary Map, Human Spot-Check, Claim Audit & Blind Reviews | All evaluated models | Noisy high-entropy log false-trigger stress test, threshold sensitivity, 50-trajectory blind human packet (Omar + PI), 0-mismatch `audit_paper.py`, 3-provider blind PDF review loop before **15 Apr 2027** freeze | Tooling ready |
