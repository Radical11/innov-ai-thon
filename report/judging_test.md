# Side test: can the model pick its own best answer? (28 Dec 2026)

The 8 tries of round 2 taught, our best version at the time, contain the right answer more often than the vote finds it: always picking a right try would score 0.552
on the mock test, against 0.341 to 0.351 for the vote. We tried two ways to close that gap without more training, on the 4,800 saved tries.

**1. Judging.** The model reads the puzzle and one of its tries, and we compare how likely it is to say "Yes, correct" with "No". We also
looked at how sure it was while writing the try. "Tells apart" is the chance that a right try gets a higher mark than a wrong try at
the same puzzle (0.5 is a coin flip).

| Signal | Tells apart | Vote weighted by it | Change, 95% range |
|---|---|---|---|
| Plain vote | | 0.351 | |
| The model's own judgement | 0.56 | 0.339 | -0.028 to +0.003 |
| The same, only its order within the puzzle | 0.56 | 0.342 | -0.024 to +0.006 |
| Average certainty while writing | 0.52 | 0.351 | -0.015 to +0.012 |
| Certainty of the answer line | 0.51 | 0.324 | -0.047 to -0.009 |

Across different puzzles its judgement is better (0.69): it can tell easy puzzles from hard ones, but not its right tries from its wrong ones.

**2. A last call for unfinished tries.** 1,116 tries ended without an answer. A second, short call asked for only the final answer line.
All 1,116 gave one, but only 141 (13%) were right, and none of the 224 on coding. Counting them in the vote lowers the score to 0.317 (-0.055 to -0.015), or
0.329 at half weight. Using them only when there is nothing else changes nothing (0.349, -0.013 to +0.008).

**Decision:** neither goes into `solve.py`. An unfinished try is mostly a sign that the model is lost, not that it was about to answer.
A judge trained for the job might do better; we didn't test that.

Repeat it with `eval/try_judging.py` and `eval/score_judging.py`. Saved marks: `logs/judging_round2_taught_merged.json.gz`.
