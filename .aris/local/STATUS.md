# Paper 3 status (AIF @ ICLR 2027)

- **Updated**: 2026-12-24 10:05 ET
- **Venue facts (checked on ai-forgetting.github.io)**: deadline 1 Feb 2027 AoE, no extension. Full paper up to 8 pages, tiny paper up to 2. Double-blind, non-archival, official ICLR 2027 style. Follows ICLR's LLM policy: AI may not be a primary author.
- **Withdrawn**: the 22 Dec 5-turn "double dissociation" and its AUROC 1.000 gate (label leak; see `results/iclr27/pillar2_multiturn/README.md`). The 2-turn +11 pp gap is not lock-in either (3.9% vs 3.1%).
- **Current design**: `itlock/crossover/`. Prior evidence x live evidence, with identical live-check text, x old tool results kept or cleared x what reasoning survives. Predictions get committed before the test split is run.
- **Compute rules**: Colab owner lane, A100/L4 only, session names `it-ow-*`, isolated session file, at most 120 units in total, 200-unit account floor. No GAIVI jobs. No Qwen.
- **PRs**: #6 (corrected, open), #7 (crossover benchmark, draft). Never merge.
- **Next**: dev-split pilot on gpt-oss-20b, freeze, commit predictions, run test split on 4 families, write paper.
