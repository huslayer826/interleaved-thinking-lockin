# Paper 3 Status — The Interleaved-Thinking Paradox (NeurIPS 2027)

- **Last Updated**: 2026-12-19 05:32 EST
- **Repository**: `huslayer826/interleaved-thinking-lockin` (private, standalone)
- **Cluster Dir**: `/data/omary/neurips27_interleaved_thinking/`
- **Deployed Immutable Snapshot**: `/data/omary/neurips27_interleaved_thinking/snapshots/fbbe3a0`
- **Slurm Prefix**: `it-*`
- **Current Stage**: **Stage 1 IN PROGRESS — Model 1/5 (`gpt-oss-20b`) COMPLETE with strong signal; Models 2–5 + White-Box awaiting HF cache path / `/data/omary` quota headroom**

## Completed Stage-1 Model 1/5: `gpt-oss-20b` (`676206`, snapshot `fbbe3a0`, 13m12s on `GPU44` A40)
- **256-Pair Controlled Suite (`medium`, mean Turn-1 `<think>` = 251.7 tok, min cell natural-ending = 96.9%)**:
  - Plan-Refuting: `keep_think` **65.2%** vs. `third_party_control` **77.3%** vs. `strip_think` **89.1%**
    - $\Delta_{\text{refute}} = \mathbf{+23.8\text{ pp}}$ (95% CI `[+18.0, +29.7]`)
    - $\Delta_{\text{self}} = \mathbf{+12.1\text{ pp}}$ (95% CI `[+6.3, +18.0]`)
  - Plan-Confirming: `keep_think` **82.8%** vs. `strip_think` **91.0%** (`api_state` 100.0% vs 82.8%, `config_drift` 98.4% vs 96.9%, `sql_schema` 100.0% vs 100.0%; `code_debug` 32.8% vs 84.4% due to Harmony native-tool formatting on `code_debug`)
  - Double-Dissociation Interaction $\Delta_{\text{DD}} = \mathbf{+15.6\text{ pp}}$ (95% CI `[+9.0, +23.0]`); across the 3 clean JSON domains (`api_state` + `config_drift` + `sql_schema`, 192 pairs), true crossover holds: `keep_confirm` 99.5% > `strip_confirm` 93.2% (+6.3 pp) AND `strip_refute` 97.9% > `keep_refute` 80.2% (+17.7 pp) ($\Delta_{\text{DD}} = +24.0$ pp).
  - **Out-of-Sample SGTE (32 cal → 224 held-out pairs)**: AUROC **0.783** (`medium`) → **0.814** (`extended`), mixed solve rate **92.9%** vs. `keep` **73.4%** (**+19.4 pp**, CI `[+15.4, +23.9]`) and vs. `strip` **90.8%** (**+2.0 pp**, CI `[+0.9, +3.3]`), active KV reduction **−20.9%** (`medium`) / **−41.9%** (`extended`).
- **Official 100-Task BFCL-v3 Multi-Turn Slice**: OOS prefill surprise AUROC **0.871**, `strip_refute` 12.0% > `keep_refute` 6.0%, `SGTE` mixed exact-match **7.5%** vs `keep` **3.75%** (exact-match low overall because BFCL expects exact positional/kwarg syntax without full docstrings; `func_name_match` 16.3% SGTE vs 13.8% strip).

## Running
- None (awaiting user decision on HF cache path / `/data/omary` quota before downloading the remaining 4 models).

## Blocker (Action Needed)
- `/data/omary` only has ~12–13 GB ZFS quota headroom remaining, while the remaining 4 Stage-1 models (`olmo-3-7b-think`, `r1-distill-llama-8b`, `nemotron-nano-9b-v2`, `phi-4-reasoning`) need ~76 GB total. Need either:
  1. Read-only path to existing HF cache on GAIVI, OR
  2. Approval to cache HF weights under `/home/o/omary/.cache/huggingface` (`/home` has 9.6 TB free) while keeping all Paper 3 code/logs/results in `/data/omary/neurips27_interleaved_thinking/`, OR
  3. Freeing ~80 GB on `/data/omary`.

## Open PRs (None Merged)
- PR #1: https://github.com/huslayer826/interleaved-thinking-lockin/pull/1
- PR #2: https://github.com/huslayer826/interleaved-thinking-lockin/pull/2
- PR #3 (`fbbe3a0`): https://github.com/huslayer826/interleaved-thinking-lockin/pull/3
