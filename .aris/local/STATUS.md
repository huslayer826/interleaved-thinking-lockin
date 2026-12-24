# STATUS (re-read after every compaction)

Updated 2026-12-24 14:50 ET.

- **Kill check PASSED** on gpt-oss-20b: H1 +18.2 [10.4, 26.0]; H2 to H5 also supported. See `docs/crossover_results.md`.
- **Data:** `results/crossover/test_gpt-oss-20b/` (committed, checksums inside). Raw copy with cache in `results/raw/crossover/`.
- **Design is frozen** at fc97cfe. Nothing about items, prompts, scoring or policies may change.
- **Next:** Olmo-3-7B-Think and Nemotron-Nano-9B-v2 (fit an L4), Phi-4-reasoning (14B, needs an A100). `colab_main.sh dev <model>` first, read it, then `test <model>`. `scripts/colab_acquire.sh` starts the gpt-oss dev check by default: pass the next model before using it again.
- **BLOCKED ON OMAR:** Paper 4's Colab search pauses while we hold a session. Do not request a GPU until Omar says which paper goes first.
- **GPU:** no sessions. VM it-ow-l4-1224b stopped 14:43.
- **Budget:** 13.7 of 120 units spent, balance 863.16.
- **PRs:** #6 open, #7 draft. Never merge.
