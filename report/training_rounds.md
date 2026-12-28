# Training rounds 1 and 2 (27 and 28 Dec 2026)

Four LoRA adapters for Qwen3-1.7B, each tested with 8 tries on all 600 mock puzzles. Every answer is in `logs/mock600_round*.gz`, and
settings, loss logs, GPU hours and weight SHA-256s are in `logs/round*_*/`. Votes are scored with the current `solve.py`.

| Version | Training examples | Seen | Harder | Unseen | Objective, one try | Objective, vote over 8 | Tokens per try |
|---|---|---|---|---|---|---|---|
| Untouched | 0 | 0.340 | 0.090 | 0.178 | 0.176 | 0.278 | 494 |
| Round 1, own solutions | 3,453 | 0.354 | 0.087 | 0.222 | 0.193 | 0.263 | 496 |
| Round 1, own + organisers' solutions | 4,245 | 0.369 | 0.113 | 0.220 | 0.210 | 0.259 | 372 |
| Round 2, own solutions + public puzzles | 5,734 | 0.357 | 0.099 | 0.214 | 0.198 | 0.284 | 497 |
| **Round 2, the same + teacher's solutions** | 7,294 | 0.422 | 0.115 | 0.205 | **0.214** | **0.341** | 532 |

Seen, harder and unseen are accuracy with one try. The best version's vote scores 0.520 / 0.220 / 0.344.

## What each part adds

Change in objective, with a 95% range from resampling the puzzles 1,000 times.

| Compared | One try | Vote over 8 |
|---|---|---|
| Best version against untouched | +0.038 (+0.020 to +0.055) | +0.062 (+0.024 to +0.103) |
| Teacher's solutions (round 2 taught against round 2 own) | +0.016 (-0.003 to +0.035) | +0.057 (+0.019 to +0.095) |
| Public puzzles (round 2 own against round 1 own) | +0.005 (-0.008 to +0.019) | +0.021 (-0.014 to +0.055) |
| Organisers' solutions (round 1 mixed against round 1 own) | +0.017 (0.000 to +0.036) | -0.004 (-0.042 to +0.031) |
| Own solutions only (round 1 own against untouched) | +0.017 (+0.002 to +0.031) | -0.016 (-0.051 to +0.020) |

- The teacher is the only added part with a clear effect on the vote.
- The organisers' short solutions cut tokens by 25% and almost end cut-off answers on seen and harder puzzles (2%), but the vote gains nothing.
- We picked the best of four on this same mock test, so its true score is probably a little lower than 0.341.

## More tries still help the best version

Average of 30 random orders: 1 try 0.216, 4 tries 0.292, 8 tries 0.338. Mixing its votes with another version's scored lower than using
the same number of its own (4 + 4 against 8: 0.303 and 0.339).

## Still weak

Harder coding stays at 0% for every version. With one try the best version gets 6% of harder scheduling and 7% of harder calendar
puzzles, and 29% of its tries on harder puzzles are still cut off at 1,024 tokens.

## How training changed the mistakes

Untouched against the best version, 8 tries on each of the 600 puzzles.

| | Untouched | Best version |
|---|---|---|
| Right answer, but not on the answer line (new types) | 4.6% of tries | 0% |
| Right when all 8 tries agree | 65% (52 puzzles) | 95% (40 puzzles) |
| Cut off at 1,024 tokens (all tries) | 20% | 22% |
| Harder puzzles right at least once in 8 tries | 31% | 38% |

Cut-offs come mostly from four types. For the best version: harder scheduling 83% of tries, harder coding 74%, letter arithmetic 65%,
harder seating 56%. Shorter solutions for these are the clearest next gain.
