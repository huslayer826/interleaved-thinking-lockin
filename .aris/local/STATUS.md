# Paper 3 Status — AIF @ ICLR 2027 Workshop Revival

- **Last Updated**: 2026-12-22 18:18 ET
- **Repository**: `huslayer826/interleaved-thinking-lockin` (public, standalone)
- **Target Venue**: **AIF @ ICLR 2027** (*AI Forgetting: The Intentional and Unintentional Sides of Knowledge Evolution*, ~Feb 1, 2027 AoE, 4.00-page main text + unlimited refs/appendices)
- **Compute Policy**: **ZERO GAIVI** (`it-*` = 0); **Colab `owner` lane ONLY** (`--gpu A100` 40GB / `--gpu L4` 24GB ONLY; isolated config `.aris/local/colab_sessions.json`; cap `<= 120` units, `200`-unit floor; zero Qwen).
- **Current Stage**: **CPU Redesign, Bug Fixes, 5-Turn Stateful Suite, CS-GTE, & Pre-Registration COMPLETE (44/44 pytest passing) → Starting Colab A100 Pillar-1 Runs**

## Completed CPU Deliverables (`iclr2027/workshop-redesign`)
- Fixed `Olmo3Renderer`: stripped conflicting `"Exact Turn-2 JSON schema"` hint so `keep` and `strip` both use native `<function_calls>`.
- Fixed `parse_reasoning_output` (`prompt_prefills_think`) & `scripts/run_stage1_rewrites.py` (`max_tokens=4096` + strict rejection of truncated/meta-commentary rewrites) & `scripts/run_stage1_turn1.py` (strictly require closed `think_close`).
- Fixed `scripts/run_stage1_whitebox.py`: direct `.to("cuda")` in `bfloat16` (no `accelerate` crash) + layer-wise attention telemetry.
- Added format-invariant **Contrastive Surprise (`CS-GTE`: $\Delta S = \text{NLL}_{\text{keep}} - \text{NLL}_{\text{strip}}$)** alongside raw prefill NLL (`SGTE-Raw`) in `itlock/sgte/surprise.py` and `scripts/run_stage1_turn2.py`.
- Built **5-Turn Stateful Horizon Benchmark** (`itlock/benchmark/multiturn_stateful.py`, 128 paired 5-turn episodes across 4 domains) + multi-turn renderers on all 5 families + `scripts/run_multiturn_stateful.py`.
- Committed pre-registration (`docs/iclr2027_workshop_prereg.md`) and unit tests (`tests/test_iclr2027_workshop_redesign.py`); `44/44` pytest passing.

## Running
- None yet (checking `colab usage` & `colab sessions` before launching first `it-ow-a100-*` job).
