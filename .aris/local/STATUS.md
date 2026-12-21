# Paper 3 Status — The Interleaved-Thinking Paradox (NeurIPS 2027)

- **Last Updated**: 2026-12-19 23:15 ET
- **Repository**: `huslayer826/interleaved-thinking-lockin` (private, standalone)
- **Cluster Dir**: `/data/omary/neurips27_interleaved_thinking/` (code snapshots, logs, results ONLY — zero model weights)
- **HF / vLLM Cache**: `/home/o/omary/.cache/{huggingface,vllm}` (plus read-only `gpt-oss-20b` from `/data/omary/plr_eval_asiaccs_20261117/shared/models/gpt-oss-20b` with `HF_HUB_OFFLINE=1`)
- **Deployed Immutable Snapshot**: `/data/omary/neurips27_interleaved_thinking/snapshots/2430261`
- **Slurm Prefix**: `it-*`
- **Current Stage**: **GATE P3-G1 RESOLVED: FAIL — GPU WORK STOPPED, AWAITING OMAR**

## Gate P3-G1 Outcome (`FINAL_VERDICT.md`)
- **Verdict**: **FAIL** (Criterion (b) failed cleanly on primary model `gpt-oss-20b`; GPU work halted immediately per Step 7).
- **`gpt-oss-20b` (`676437` + `676441`, `GptOssNativeHarmonyRenderer`, $n=255$, `NE >= 96.1%` on `keep`/`strip`/`arm_b`/`arm_c`)**:
  - `keep_refute 69.4%` vs `strip_refute 80.4%` $\implies \Delta_{\text{refute}} = \mathbf{+10.98\text{ pp}}$ (`[+6.27, +16.08]`, PASS)
  - `keep_confirm 92.2%` vs `strip_confirm 93.7%` $\implies \Delta_{\text{confirm}} = \mathbf{-1.57\text{ pp}}$ (`[-5.49, +2.35]`, **FAIL**; `keep <= strip` on all 4 domains)
  - $\Delta_{\text{DD}} = +9.41\text{ pp}$ (`[+3.53, +15.69]`, driven solely by refuting penalty)
  - `arm_b_refute 66.7%` (`-2.75 pp [-7.84, +2.35]`); `arm_c_refute 72.2%` (`+2.75 pp [-2.75, +8.25]`); `arm_a` (`676440`) contaminated by OLMo-3 1024-tok rewrite truncation (`7.03x` ratio).
  - OOS SGTE ($n=223$): AUROC `0.505` (chance), `SGTE 83.6%` < `strip 86.8%` (`-3.14 pp [-5.83, -0.67]`).
- **`allenai/Olmo-3-7B-Think` (`676438` + `676439` + `676442`, `Olmo3NativeFunctionRenderer`, $n=66$ kept due to 2048-tok Turn-1 truncation)**:
  - `keep_confirm 84.8%` vs `strip_confirm 83.3%` ($\Delta_{\text{confirm}} = +1.52\text{ pp}$ `[-9.09, +12.12]`, NS)
  - `keep_refute 68.2%` vs `strip_refute 72.7%` ($\Delta_{\text{refute}} = +4.55\text{ pp}$ `[-7.58, +16.67]`, NS)
  - $\Delta_{\text{DD}} = +6.06\text{ pp}$ (`[-9.09, +21.21]`, NS); OOS SGTE ($n=53$): AUROC `0.772`, `SGTE 79.2%` vs `strip 77.4%` (`+1.89 pp`, NS).
  - White-box (`676443`) failed in 13s on missing `accelerate`; not re-run since P3-G1 already failed.

## Running
- None (zero `it-*` jobs on GAIVI).

## Open PRs (None Merged)
- PR #1 (`1b0f27e`): https://github.com/huslayer826/interleaved-thinking-lockin/pull/1
- PR #2 (`49622a6`): https://github.com/huslayer826/interleaved-thinking-lockin/pull/2
- PR #3 (`fbbe3a0`): https://github.com/huslayer826/interleaved-thinking-lockin/pull/3
- PR #4 (`2430261`): https://github.com/huslayer826/interleaved-thinking-lockin/pull/4
- PR #5: Gate P3-G1 `FINAL_VERDICT.md` + committed summary JSONs (opening next)
