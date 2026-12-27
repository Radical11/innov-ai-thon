# Baseline and voting (27 Dec 2026)

Untouched Qwen3-1.7B on the 400-puzzle mock test (200 seen, 200 unseen, no harder puzzles yet), one Kaggle T4.
Every answer is in `logs/mock_untouched_qwen3-1.7b.generations.jsonl.gz`.

## More tries help, but cost time

| Tries per puzzle | Seen | Unseen | Objective | Tokens per puzzle | Estimated time for 2,000 puzzles on a T4 |
|---|---|---|---|---|---|
| 1 | 0.355 | 0.178 | 0.238 | 447 | 24 min |
| 2 | 0.367 | 0.199 | 0.258 | 896 | 49 min |
| 4 | 0.393 | 0.224 | 0.284 | 1,792 | 98 min |
| up to 8 | 0.411 | 0.238 | 0.300 | 3,423 | 187 min |
| up to 16 | 0.414 | 0.260 | 0.317 | 6,436 | 352 min |

The run itself used up to 16 tries and scored seen 0.415, unseen 0.275, objective 0.328. The table is an average over 60
random orderings of that run's answers, so its last row differs slightly. Times assume the 610 tokens per second we measured.
With 200 puzzles in each split, a difference of a few points is within chance.

Within the same time budget, the stopping rules we compared (when to stop, how many to ask at once) scored within 0.01 of each
other. Giving up early on puzzles with no answer, or capping answers at 512 tokens, scored lower.

## What goes wrong

- 19% of tries hit the 1,024-token limit, and 20% never give an answer.
- Worst for running out: letter arithmetic (64% of tries give no answer), scheduling (39%), coding (27%).
- Agreement is a useful signal: when the first 4 tries all agree the answer is right 63% of the time; with no two alike, 19%.
- Lowest single-try accuracy: letter arithmetic 13%, coding 15%, machines and direction 18%, cubes 19%, blood relations 20%.

## What this means for training

Teach the model short solutions that always finish. Fewer wasted tokens means more tries fit in the time limit, and the
tie-breaker is tokens per puzzle.

## All 600 puzzles, with the harder section

8 tries per puzzle (`logs/mock600_untouched_qwen3-1.7b.generations.jsonl.gz`). These are the numbers new models are compared with.

| | Seen | Harder | Unseen | Objective |
|---|---|---|---|---|
| One try (average of 8) | 0.340 | 0.090 | 0.178 | **0.176** |
| Vote over 8 tries | 0.430 | 0.160 | 0.260 | **0.261** |
| Right at least once in 8 | 62% | 31% | 54% | |
| Tries cut off at 1,024 tokens | 9% | 28% | 24% | |

Harder, one try, by type: coding 0%, scheduling 4%, direction 5%, calendar 6%, series 6%, blood 16%, seating 16%, arithmetic 18%.
We wrote the harder puzzles ourselves, so the organisers' harder section may be easier or tougher than this.
