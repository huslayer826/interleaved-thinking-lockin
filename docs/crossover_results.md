# Crossover results

Scored by the rules in `crossover_predictions.md`, frozen at `fc97cfe` before any test ticket was run. Numbers come from `results/crossover/summary.json`; `scripts/audit_paper.py` recomputes the rates from the raw episodes.

## gpt-oss-20b (24 December 2026)

4,608 episodes: 96 tickets, 24 cells of 192. Colab L4, vLLM 0.35.0, greedy, medium effort, 4,096 tokens per turn.

| | Prediction | Result (points, 95% interval) | Supported |
|---|---|---|---|
| H1 | Keeping reasoning adds lock-in, results visible | +18.2 [+10.4, +26.0] | yes, above the 5-point bar |
| H2 | Transplanted reasoning moves the choice | agree -18.6 [-24.2, -13.2]; conflict +22.3 [+15.6, +29.5] | yes |
| H3 | Keeping reasoning adds recall, results removed | +87.0 [+81.0, +92.2] | yes, partly by design |
| H4 | Stripping beats keeping once notes hold the facts | +10.2 [+5.7, +14.8] | yes |
| H5 | Strip with notes beats keep, and beats strip, without notes | +17.2 [+9.6, +25.0]; +94.0 [+90.1, +97.4] | yes |

Success in percent:

| Reasoning | Visible, agree | Visible, conflict | Removed, agree | Removed, conflict | Notes, agree | Notes, conflict |
|---|---|---|---|---|---|---|
| Keep all | 97.9 | 72.4 | 86.5 | 67.2 | 96.9 | 70.8 |
| Strip all | 97.9 | 90.6 | 0.0 | 0.0 | 96.9 | 91.1 |
| Keep last | 97.9 | 95.3 | 0.0 | 0.0 | 96.9 | 94.8 |
| Keep + reminder | 100.0 | 90.1 | 85.4 | 76.6 | 100.0 | 84.4 |

## What limits this

- One model. The plan calls a finding general only if it holds in at least 3 of 4.
- **A one-sentence reminder does as well as stripping when results are visible** (-0.5 [-7.3, +6.2] on conflict success). With notes it still leaves more lock-in than stripping (+8.9 [+1.0, +17.7]).
- **The effect differs by domain.** Lock-in added by keeping, results visible: database +33.3 [+16.7, +50.0], config +27.1 [+10.4, +43.8], API +10.4 [-4.2, +25.0], code +2.1 [0.0, +6.2].
- Stripping does not remove lock-in: 7.8% remains with results visible, since the model can form the same belief again from old telemetry.
- With results removed, stripped agents ran out of turns in 95.8% of episodes. That zero is close to built in.
- Surprise is a poor detector. Across tickets, the live check's likelihood barely separates conflict from agree (AUROC 0.58 with reasoning kept, 0.50 without). On the same text it is higher under conflict 90.7% of the time with reasoning kept and 48.8% without.
- Notes were complete in 96.4% of 384 cases.
- 88.9% of kept episodes could take a transplant. The rest did not follow the standard order of calls.
- The tickets are synthetic.
