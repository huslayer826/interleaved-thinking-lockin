# Paper 3 Status — The Interleaved-Thinking Paradox (NeurIPS 2027)

- **Last Updated**: 2026-12-18
- **Repository**: `huslayer826/interleaved-thinking-lockin` (private, standalone)
- **Cluster Dir**: `/data/omary/neurips27_interleaved_thinking/` (not yet deployed; zero GPU runs in Stage 0)
- **Slurm Prefix**: `it-*`
- **Current Stage**: **Stage 0 COMPLETE (Zero GPU) — Waiting on GAIVI GPU clearance & green light for Stage 1**

## Completed (Stage 0)
- [x] Read-only GAIVI queue & storage check (`squeue -u omary` shows 5 active/pending non-`it-` jobs: `au-oss12`, `au-oss20`, `au-nemo9`, `ar-w-olf`, `ar-w-phi`; 141T free on `/data/omary`; read-only `shared_venv` has Python 3.11.14, torch 2.9.0+cu128, transformers 4.57.3, vllm 0.11.2, numpy 2.2.6, scipy 1.17.0).
- [x] Created private standalone GitHub repo `huslayer826/interleaved-thinking-lockin` (`main` at `db59d1e`).
- [x] Built `itlock/` package: allowlisted non-Qwen model registry & strict Qwen ban guard, GPU SM >= 8.0 guard, 256-pair Controlled Multi-Turn Belief-Revision Benchmark (64x4 domains, SHA-256 `717d985b520179eeaa9f9719363a51b1644401a8f0117e61bcf2b78ae97f0ad1`), Turn-2 counterfactual builders (`keep_think`, `strip_think`, length-matched `third_party_control`, `sunk_length` sweep, `forced_reflection`), white-box PyTorch/HF mechanistic hook harness (pure Transformer + hybrid Mamba-Transformer SSM), zero-extra-pass SGTE prototype + 4D radix visibility masks, SLURM template (`it-s1-template`), and 24/24 passing deterministic offline pytest tests.
- [x] Committed timestamped pre-run forecasts (`docs/stage1_forecasts.md`) strictly BEFORE any GPU execution.
- [x] Completed full-paper Novelty & Literature Audit (`docs/novelty_audit.md`) across 56+ full papers up to Dec 2026 (confirming zero direct scoop on all 4 claims and mapping 7 high-priority overlaps & main-table baselines).
- [x] Opened and linked stacked PR #1 (`stage0/harness-and-forecasts` -> `main`) and PR #2 (`stage0/novelty-audit` -> `stage0/harness-and-forecasts`); zero PRs merged.

## Running
- None (0 GPU jobs submitted in Stage 0; 0 background tasks).

## GAIVI Queue / GPU State (Latest Check)
- 5 competing non-`it-` jobs by `omary`: `au-oss12` (PD on `Quick,general`), `au-oss20` (R, GPU44), `au-nemo9` (R, GPU44), `ar-w-olf` (R, GPU42), `ar-w-phi` (R, GPU44).
- Partition summary: `general` 9/4/1/14 (A/I/O/T), `nopreempt` 1/2/0/3, `Quick` 3/0/1/4, `Extended` 1/1/0/2.

## Blockers / Risks
- **GAIVI contention**: Competing `omary` jobs (`au-*`, `ar-*`) are currently running and pending on `general`/`Quick`. Per compute hygiene rules, holding all `it-*` GPU submissions until slots clear and user gives green light.
- **Nemotron-Nano-9B-v2 kernels**: `mamba_ssm` and `causal_conv1d` are absent from the read-only `shared_venv`; will verify PyTorch fallback or create an isolated venv under `/data/omary/neurips27_interleaved_thinking/venv` when Stage 1 starts.
- **PI Collaborator Access**: Ready to add PI as collaborator on `huslayer826/interleaved-thinking-lockin` upon user's instruction.

## Next Step
Re-check `squeue -u omary` when ready and obtain user's green light to deploy an immutable snapshot under `/data/omary/neurips27_interleaved_thinking/` and launch Stage-1 (`it-s1-*`) 7B–20B runs + white-box mechanistic intervention.
