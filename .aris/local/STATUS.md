# STATUS (re-read after every compaction)

Updated 2026-12-24 11:50 ET.

- **Design frozen.** `docs/crossover_predictions.md`, commit fc97cfe, pushed. Test fingerprint 85a64364... Nothing about items, prompts, scoring or policies may change now.
- **Factors:** evidence (agree, conflict) x old results (visible, removed, notes) x reasoning (keep, strip, last1, keep_remind), plus transplant and surprise.
- **Next:** on a GPU: `scripts/colab.sh start <session> main "bash scripts/colab_main.sh gpt-oss-20b --effort medium"`, with `scripts/colab.sh keepalive <session>` in the background. This is the kill check: H1 must hold with at least 5 points. Then the other three models.
- **GPU:** Colab L4 and A100 both returned 503 on every try since 10:04. Loop: `scripts/colab_acquire.sh`.
- **Budget:** 7.6 of 120 units spent, balance 869.30, 0 sessions.
- **Dev pilots only (never report as results):** `dev_fresh` strip with notes 16/16, keep with results removed 11/16, strip with results removed 0/16.
- **Paper:** `paper/main.tex`; setup and related work drafted. Numbers, table and figure come from `scripts/make_paper_assets.py`; audit with `scripts/audit_paper.py`; bibliography from `scripts/build_bib.py`.
- **PRs:** #6 open, #7 draft. Never merge.
