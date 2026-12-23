# Paper 3 Status — AIF @ ICLR 2027 Workshop Revival

- **Last Updated**: 2026-12-22 23:23 ET
- **Repository**: `huslayer826/interleaved-thinking-lockin` (public, standalone)
- **Target Venue**: **AIF @ ICLR 2027** (*AI Forgetting: The Intentional and Unintentional Sides of Knowledge Evolution*, ~Feb 1, 2027 AoE, 4.00-page main text + unlimited refs/appendices)
- **Compute Policy**: **ZERO GAIVI** (`it-*` = 0); **Colab `owner` lane ONLY** (`--gpu A100` 40GB / `--gpu L4` 24GB ONLY; isolated config `.aris/local/colab_sessions.json`; cap `<= 120` units, `200`-unit floor; zero Qwen).
- **Current Stage**: **Breakthrough Pillar-2 5-Turn Stateful Result Banked on `gpt-oss-20b` (`d_DD = +16.5 pp`, `OOS SGTE = 95.3%`); waiting on transient Colab `A100`/`L4` HTTP 503 outage (~2h) before completing remaining 3 families + White-Box**

## Completed & Committed (`iclr2027/workshop-redesign`, PR #6)
- CPU redesign, Pillar-1 renderer/rewrite/white-box fixes, Contrastive Surprise (`CS-GTE`), 5-turn stateful horizon benchmark (128 pairs), pre-registration (`docs/iclr2027_workshop_prereg.md`), `44/44` pytest passing, official ICLR 2027 LaTeX style (`paper/iclr2027_conference.{sty,bst}`), verified `paper/references.bib`, `scripts/make_workshop_figures.py`, and `scripts/audit_paper_claims.py`.
- **`gpt-oss-20b` Pillar-2 5-Turn Stateful (`results/iclr27/pillar2_multiturn/gpt-oss-20b/gpt-oss-20b_multiturn_summary.json`, native Harmony, $n=91$ active pairs, `100.0%` NE in every cell)**:
  - `keep_all` confirm `100.0%` vs `strip_all` confirm `93.4%` ($\Delta_{\text{confirm}} = \mathbf{+6.6\text{ pp}}$ `[+2.2, +12.1]`)
  - `strip_all` refute `87.9%` vs `keep_all` refute `78.0%` ($\Delta_{\text{refute}} = \mathbf{+9.9\text{ pp}}$ `[+0.0, +19.8]`; lock-in `20.9%` vs `3.3%`)
  - $\Delta_{\text{DD}} = \mathbf{+16.5\text{ pp}}$ `[+6.6, +27.5]`; sliding-window `last_1` collapsed to `67.0%`/`74.7%`.
  - OOS Zero-Extra-Pass `SGTE-Raw` ($n=75$ held-out pairs): AUROC `1.000`, mixed accuracy **`95.3%`** (matching Oracle) — beating `keep_all` (`87.3%`, `+8.0 pp [+3.3, +13.3]`), `strip_all` (`92.7%`, `+2.7 pp [+0.7, +5.3]`), and `random_matched` (`90.0%`, `+5.3 pp [+2.7, +8.3]`).

## Running / Blocked
- Nothing running (`balance = 869.30` units, `0.00/hr`, `~7.6` total units spent).
- Both Colab `owner` `A100` and `L4` allocations have returned HTTP 503 capacity errors since 22:25 ET (~2h). Retrying automatically every 45m.
