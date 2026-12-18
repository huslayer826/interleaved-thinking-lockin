# The Interleaved-Thinking Paradox

**Why Keeping Past Reasoning Causes Belief Lock-In When Tools Contradict the Plan — and Surprise-Gated Thought Eviction (SGTE)**

Standalone research repository for our NeurIPS 2027 study investigating the causal double-dissociation of preserving interleaved `<think>` traces across multi-turn tool-using agent trajectories, its mechanistic basis across pure Transformer and hybrid Mamba-Transformer SSM architectures, and zero-extra-pass **Surprise-Gated Thought Eviction (SGTE)**.

## Repository Layout

- `itlock/` — Core Python package:
  - `models.py` — Allowed open-weight reasoning model registry, architecture metadata (pure Transformer vs. hybrid SSM), strict model-policy guards, and GPU compute-capability checks.
  - `trace.py` — Interleaved `<think>` span parser, natural-ending telemetry, and Turn-2 counterfactual builders (`keep_think`, `strip_think`, `third_party_control`, `sunk_length`).
  - `benchmark/` — 256-pair Controlled Multi-Turn Belief-Revision Benchmark across 4 stateful domains (code debugging, SQL schema mismatch, API state mutation, file/config state drift) with matched `plan_confirming` and `plan_refuting` arms.
  - `sgte/` — Free prefill surprise metrics (NLL / entropy jump on `<tool_response>`), selective thought-eviction policy, and radix-compatible 4D visibility mask / KV footprint simulator.
  - `whitebox/` — White-box PyTorch/HuggingFace attention capture, KV attention-logit dampening intervention, logit-lens belief-update tracking, and hybrid SSM vs. Transformer layer dispatch.
  - `eval/` — End-to-end experiment runner, paired bootstrap 95% CI estimators, double-dissociation interaction tests, and Stage-1 Go/No-Go gate evaluator.
- `docs/` — Pre-run forecasts (`stage1_forecasts.md`) and full-paper literature & novelty audit (`novelty_audit.md`).
- `scripts/` — CLI entrypoints and SLURM job templates (`it-*` prefix).
- `tests/` — Deterministic offline unit test suite (`pytest`).

## Quickstart (Offline Tests)

```bash
pytest -q
```
