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
| Vote over 8 tries, ignoring unreadable votes | 0.430 | 0.160 | 0.305 | **0.278** |
| Right at least once in 8 | 62% | 31% | 54% | |
| Tries cut off at 1,024 tokens | 9% | 28% | 24% | |

Harder, one try, by type: coding 0%, scheduling 4%, direction 5%, calendar 6%, series 6%, blood 16%, seating 16%, arithmetic 18%.
We wrote the harder puzzles ourselves, so the organisers' harder section may be easier or tougher than this.

## Voting rules compared (`eval/try_voting.py`)

Average of 60 random orders of the same 4,800 answers, so the figures differ slightly from the table above. The change is against a
plain vote over the same number of tries, with a 95% range from resampling the puzzles.

| Rule, up to 8 tries | Objective | Tokens per puzzle | Change |
|---|---|---|---|
| Plain vote, before the fix | 0.258 | 3,956 | |
| **Ignore votes that are only math symbols** | **0.276** | 3,956 | +0.018 (+0.009 to +0.028) |
| The same, stop when 4 agree (`solve.py` now) | 0.276 | 3,758 | none |
| The same, stop when 3 agree | 0.275 | 3,611 | none |
| The same, stop when 2 agree | 0.274 | 3,447 | -0.001 (-0.003 to 0.000) |
| The same, shorter answers count more | 0.278 | 3,956 | +0.003 (-0.011 to +0.016), within chance |

The last four are compared with the fixed vote. The fix: the model often ends "Final Answer:", then "$$", then a boxed number. The
answer line then reads "$$", and "$$" was winning votes. It is in `solve.py`. Weighting by length isn't, because the gain is unproven.

## Undecided puzzles first (28 Dec)

When time is short, tries are better spent on puzzles whose answers still disagree. We replayed the saved answers through the old and
new `solve.py`, stopping both after the same number of tokens (up to 8 tries, average of 10 random orders, best trained version):

| Tokens per puzzle | Old order | Undecided first | 95% range of the change |
|---|---|---|---|
| 1,400 | 0.261 | 0.264 | +0.002 to +0.004 |
| 1,900 | 0.281 | 0.290 | +0.006 to +0.013 |
| 2,600 | 0.307 | 0.314 | +0.002 to +0.011 |
| 3,300 | 0.328 | 0.328 | -0.005 to +0.005 |
| no limit | 0.339 | 0.339 | none |

The other three models we replayed gained 0 to 0.009, apart from round 1 mixed at 1,900 and 2,600 tokens (-0.003 and -0.001, within chance).
Capping tries at 896 or 768 tokens scored lower on all of them.

## Full-size timing run (28 Dec)

`solve.py` with the best trained version (round 2 taught, adapter merged into the model) on 2,000 puzzles, one Kaggle T4:
**6,258 seconds (104 minutes)**, 4.7 tries and 1,852 tokens per puzzle, 1,947 puzzles answered. Every puzzle got at least 4 tries and 737
got 6. On the 1,000 of them that have labels it gave 512 right answers. This run used the old order, before "undecided first".

Merging kept the accuracy: on the mock test the merged model scored 0.220 with one try and 0.351 with a vote over 8, against 0.214 and
0.341 with a separate adapter, which is within chance. Files: `logs/timing1/`. Merged weights' SHA-256:
`0b384cec8a822e4d6083fa280652cbf839dd125e19acc62ccefa9c3a500a07da`.

## The final script on two GPUs (28 Dec)

The same model with "undecided first", run on a teammate's Kaggle account. Its merged weights have the same SHA-256 as ours.

| Run on one T4 | Time | Tries per puzzle | Tokens per puzzle | Result |
|---|---|---|---|---|
| 2,000 puzzles, old order | 6,258 s | 4.7 | 1,852 | 512 of 1,000 labelled dev puzzles right |
| 2,000 puzzles, undecided first | 6,276 s (105 min) | 4.0 | 1,728 | 512 of 1,000 (35 gained, 35 lost) |
| 600 mock puzzles, undecided first | 6,284 s | 10.4 | 5,767 | objective 0.341 (0.535 / 0.215 / 0.344) |

- Undecided first made no difference on the dev puzzles, so the small gain in our replay isn't confirmed.
- 10.4 tries per puzzle score the same as 8 (0.341 and 0.341 to 0.351). More tries stop helping there, so a further gain has to come from
  a better model or a better way to choose between its answers.

## The full-size run of our entry (29 Dec)

Round 5's **three2000**, merged, on the same 2,000 puzzles: 6,283 s (105 min), 5.4 tries and 1,941 tokens per puzzle, 1,995 answered, 609 of the
1,000 labelled practice puzzles right. Its solutions are shorter (450 tokens a try against 532), so more tries fit in the same time. Files:
`logs/round5_three2000/`. It replaced round 2 taught as our entry; see `report/training_rounds.md`.
