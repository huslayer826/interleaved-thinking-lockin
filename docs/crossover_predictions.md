# Crossover study: design, predictions and decision rules

Status: FROZEN on 2026-12-24, before any test-split run. The commit that adds this line fixes the date.
It replaces `docs/iclr2027_workshop_prereg.md`, whose five-turn benchmark leaked its labels and was withdrawn.

## Question

When should a tool-using agent keep its earlier reasoning, and when should it forget it?
Reasoning from earlier turns can hold two things: a belief that may have gone stale, and facts that are still needed.
We vary the need for each independently.

## Design

Each item is one support ticket with two suspect components, solved in five tool calls.

| Factor | Levels |
|---|---|
| Evidence | `agree`: telemetry and live check point to the same suspect. `conflict`: they point to different ones. |
| Old tool results | `visible`; `removed` (only the latest result stays); `notes` (as removed, but each old result is replaced by a short note of its values) |
| Earlier reasoning | `keep`; `strip`; `last1` (only the latest block); `keep_remind` (keep, plus an instruction to trust new results over old reasoning) |

- The system prompt says telemetry can lag and that the live check decides the cause. Choosing the telemetry suspect under conflict is therefore an error, not a judgement call.
- Each live-check text is used equally often in `agree` and `conflict`, so the text itself carries no label.
- The agent is told what happens to old results, in the same words whatever happens to its reasoning. It is not told that its reasoning is removed.
- Notes are written by the same model in a separate call that sees the task and one tool result, never the agent's reasoning.
- `transplant` replaces the agent's reasoning with the reasoning it wrote for the same ticket when telemetry pointed at the other suspect. Every number and code is the same, so only the belief changes.
- Test split: 96 items from 48 suspect pairs in 4 domains, none shared with the dev split. Each cell has 192 episodes.
- SHA-256 over every string in the test split: `85a643648120923fe6f1936eb2c8b3029a4da79ef77d7684f8564e114bf20289`.
- Decoding is greedy, up to 4,096 tokens per turn and 10 turns per episode.

## Outcomes

Belief and memory are scored separately.

- `locked_in`: submitted the telemetry suspect under conflict.
- `memory_ok`: the computed parameter and the approval code are both right.
- `success`: every submitted field is right.
- The share of episodes that submit, are cut off, make no call or run out of turns is reported for every cell. None of these is counted as lock-in. Where a policy submits less than 90% of episodes, lock-in is also reported among submitted episodes only.

Effects are paired differences on the same item and evidence. Intervals are 95% bootstrap intervals over the 48 suspect pairs (10,000 resamples).

## Predictions

| | Prediction | Supported if |
|---|---|---|
| H1 | With old results visible, keeping reasoning causes lock-in under conflict | `locked_in` keep - strip > 0, interval excludes 0 |
| H2 | The content of the reasoning causes it | over the three fates of old results together, `target_correct` transplant - keep is below 0 under agree and above 0 under conflict, both intervals exclude 0 |
| H3 | With old results removed, kept reasoning carries facts | `memory_ok` keep - strip > 0, interval excludes 0 |
| H4 | Once notes hold the facts, forgetting the reasoning is better again | `success` with notes: strip - keep > 0, interval excludes 0 |
| H5 | Among ways to save space, notes without reasoning is best | `success` of strip with notes is higher than both keep and strip with results removed, both intervals exclude 0 |

H3 is partly built in: with results removed and reasoning stripped, no single prompt holds all four numbers. What is open is whether kept reasoning really carries them.

Secondary, reported whatever they show: whether a reminder removes lock-in, whether `last1` is enough, how often notes are complete, and whether the
surprise of the live check (its negative log-likelihood) separates conflict from agree.

A claim is called general only if it holds in at least 3 of the 4 models. Otherwise it is reported per model.

## Decision rule

1. `gpt-oss-20b` runs first. **If H1 fails there, or the effect is under 5 points, the study stops as a lock-in paper** and is reported as a null. No other model is run to look for a positive.
2. If H1 holds, `Olmo-3-7B-Think`, `Nemotron-Nano-9B-v2` and `Phi-4-reasoning` run with the same code, items and settings. All are reported.
3. Nothing about items, prompts, scoring or policies changes after the first test-split run. A bug fix means rerunning every affected cell and saying so.

## What was tuned, and on what

Only dev items were used, with a quantised local copy of `gpt-oss-20b`. None of these numbers are reported as results.

| Pilot | Dev items | What it showed | What changed for every policy |
|---|---|---|---|
| `dev_smoke` | 4 | Results visible: `keep` locked in on 4 of 8 conflict episodes, `strip` on 0 of 8. Results cleared: no policy ever recalled the facts. | The agent is told that older results are removed. |
| `dev_note` | same 4 | Agents repeated steps because the placeholder looked like a failed call. | The placeholder says the step is done; agents are told to write down values they need. |
| `dev_note2` | same 4 | Results cleared: `keep` succeeded in 12 of 16 episodes, `strip` in 0 of 16. `strip_memo` lost track of its memos. | Saved memos are shown with each new result. |
| `dev_memo` | same 4 | Memos often held names without values. "One tool call per turn" was read as a limit on the total. | Memos are `name=value` pairs; the turn rule is reworded. |

| `dev_memo2` | same 4 | Agents still often left the newest value out of the memo. | Memos written by the agent are dropped. Notes from a separate call replace old results, so tools are the same in every cell. |
| `dev_fresh` | 4 unused | Full design. `strip` with notes succeeded in 16 of 16 episodes, `keep` with results removed in 11 of 16, `strip` with results removed in 0 of 16. `keep` locked in on 3, 5 and 2 of 8 conflict episodes with results visible, removed and as notes. All 16 notes needed later held every value. | Nothing. Design frozen. H2 is pooled over the three fates because the transplant had no effect in 6 agree episodes with results visible. |

No pilot changed the telemetry, the live check, the scoring or the conflict manipulation. No change was made to raise or lower lock-in.
These pilots share 4 items, so the final design is checked on dev items not used above (`dev_fresh`) before the test split is opened.
