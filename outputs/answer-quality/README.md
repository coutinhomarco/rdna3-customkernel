# Answer quality on long prompts

Enabling thinking raised exact structured answers from **0/8 to 8/8 at 64K** and from **1/8 to 8/8 at 128K** for both HIP v2 and v3. With thinking enabled, the final answers matched byte for byte between builds on all 16 window/task combinations. The scores cover these eight tasks on this fixture. [Raw answers, grades, token counts and timings](matched-answers.json)

| Context window | Build | Direct JSON | JSON with thinking | Direct coding cases | Direct incident handoff |
|---|---|---:|---:|---:|---:|
| 64K | HIP v2 | 0/8 | 8/8 | 290/290 | 1/1 |
| 64K | HIP v3 | 0/8 | 8/8 | 290/290 | 1/1 |
| 128K | HIP v2 | 1/8 | 8/8 | 290/290 | 1/1 |
| 128K | HIP v3 | 1/8 | 8/8 | 290/290 | 1/1 |

The structured tasks cover configuration precedence, invoices, retry boundaries, midnight handoffs, pager ownership, missing information, conflicting archives and event ordering. Answers must parse to the expected JSON shape and value. Both formatting and substantive reasoning errors appeared in direct answers. [Fixture and expected values](../rdna3-decode-v3/bench/fixture.py) · [Scoring](../rdna3-decode-v3/bench/score.py)

Within each context size and thinking setting, v2 and v3 restored the same prompt checkpoint. Each task started from a long source-tree prompt and was graded on the final visible response. The requests used temperature zero and seed 42. The thinking runs allowed up to 2,048 generated tokens, compared with 1,600 in direct mode. Each build produced one answer per task, window and mode. Run the v3 benchmark with `--reason --expanded` to reproduce the eight thinking tasks. [Server benchmark](../rdna3-decode-v3/bench/compare.py)
