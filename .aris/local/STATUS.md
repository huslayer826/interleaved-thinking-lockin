# Paper 3 Status — The Interleaved-Thinking Paradox (NeurIPS 2027)

- **Last Updated**: 2026-12-18
- **Repository**: `huslayer826/interleaved-thinking-lockin` (private, standalone)
- **Cluster Dir**: `/data/omary/neurips27_interleaved_thinking/` (not yet deployed; zero GPU runs in Stage 0)
- **Slurm Prefix**: `it-*`
- **Current Stage**: Stage 0 (Zero GPU)

## Completed
- [x] Read-only GAIVI queue & storage check (`squeue -u omary` shows 5 non-`it-` jobs active/pending: `au-oss12`, `au-oss20`, `au-nemo9`, `ar-w-olf`, `ar-w-phi`; 141T free on `/data/omary`; read-only `shared_venv` has Python 3.11.14, torch 2.9.0+cu128, transformers 4.57.3, vllm 0.11.2, numpy 2.2.6, scipy 1.17.0).
- [x] Created private standalone GitHub repo `huslayer826/interleaved-thinking-lockin` and pushed initial `main` (`db59d1e`).

## In Progress
- [ ] Stage-1 Experimental Suite (`itlock/`), 256-pair controlled benchmark, white-box PyTorch/HF hook harness, SGTE prototype, and deterministic offline pytest suite.
- [ ] Pre-run forecasts (`docs/stage1_forecasts.md`) committed BEFORE any GPU call.
- [ ] Full-paper literature & novelty audit (`docs/novelty_audit.md`) across KV pruning, multi-turn belief tracking, and cognitive lock-in / hybrid SSMs.
- [ ] Stacked PRs #1 (repo + Stage-1 harness + forecasts) and #2 (full-paper novelty audit).

## Blockers / Constraints
- **GAIVI GPU contention**: 5 competing `omary` jobs (`au-*`, `ar-*`) are currently running/queued on `general`/`Quick`. Zero GPU jobs will be submitted until Stage 0 is green AND slots are clear / user gives green light.
- **GAIVI Nemotron SSM kernels**: `mamba_ssm` and `causal_conv1d` are not in `shared_venv`; when Stage 1 runs on GAIVI, verify Nemotron-Nano-9B-v2 PyTorch fallback / `vllm 0.11.2` or install a dedicated project venv under `/data/omary/neurips27_interleaved_thinking/venv`.
- **Policy**: Qwen banned everywhere; no PR merges; no Colab; zero overlap with Paper 1 or Paper 2.

## Next Step
Finish Stage-1 suite + unit tests + forecasts on `stage0/harness-and-forecasts`, synthesize full-paper novelty audit on stacked branch `stage0/novelty-audit`, open and link PR #1 and PR #2, then report Stage-0 readiness and GAIVI queue state.
