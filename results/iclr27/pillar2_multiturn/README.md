# Withdrawn: 5-turn pilot (gpt-oss-20b, 22 Dec 2026)

`gpt-oss-20b/gpt-oss-20b_multiturn_summary.json` is kept for the record. **Do not cite it.** The commit
message calls it a double dissociation with a near-perfect gate. A later check found that neither holds.

- **The gate score was a label leak.** All 128 contradicting tool outputs contain the word `REFUTED` and
  all 128 agreeing ones contain `CONFIRMED`. The contradicting outputs are also longer. A keyword match
  would score the same AUROC of 1.000.
- **No domain shows both effects.** The gain from keeping reasoning is six `api_state` episodes. The gain
  from stripping it is twelve `config_drift` episodes, offset by three elsewhere.
- **The "amnesia" was not scored as memory loss.** The recorded amnesia rate in that cell is 0.0.
- **Turns 1 to 4 used scripted tool calls**, 37 of 128 episodes were dropped, and no per-episode records
  were saved, so the failures cannot be inspected.

The earlier 2-turn result has a related problem. On contradicted turns the scored lock-in rate was 3.9%
with reasoning kept and 3.1% with it stripped, so the 11-point accuracy gap there is not evidence of
belief lock-in.

The replacement is `itlock/crossover/`, where the tool output is identical whether it agrees or conflicts
with the earlier evidence, and belief errors and memory errors are scored separately.
