# Training rounds 1 to 5 (27 to 29 Dec 2026)

**Our entry is round 5's three2000** (last section). The sections before it were written as each round finished, so "best version" there
means round 2 taught.

Rounds 1 and 2 made four LoRA adapters for Qwen3-1.7B, each tested with 8 tries on all 600 mock puzzles. Every answer is in `logs/mock600_round*.gz`, and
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
- By section (vote over 8), the teacher adds +0.090 on seen (+0.035 to +0.155), +0.070 on harder (+0.010 to +0.135) and +0.010 on unseen
  puzzles (-0.045 to +0.065). So its gain on new types is not shown.
- A full run on one T4 allows about 1,700 tokens per puzzle. Replayed at that budget, the best version scores 0.280 (merged: 0.284) and the
  untouched model 0.231.
- We picked the best of eight versions (rounds 1 to 4) on this same mock test, so its true score is probably a little lower than 0.341.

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

## Round 3: shorter solutions for scheduling, coding and seating (28 Dec)

Round 2 taught's data, with its solutions for these three types swapped for the organisers' short ones.

| Version | Training examples | Seen | Harder | Unseen | One try | Vote over 8 | Tokens per try | Cut off (seen / harder / unseen) |
|---|---|---|---|---|---|---|---|---|
| Round 2 taught | 7,294 | 0.422 | 0.115 | 0.205 | 0.214 | **0.341** | 532 | 10% / 29% / 27% |
| short400 (400 of each type) | 7,997 | 0.366 | 0.136 | 0.224 | 0.223 | 0.298 | 401 | 1% / 2% / 27% |
| short1200 (1,200 of each type) | 10,397 | 0.404 | 0.151 | 0.206 | **0.230** | 0.323 | 402 | 1% / 2% / 27% |

- Cut-offs on seen and harder puzzles almost disappear, and one try is slightly better (short1200 against taught: +0.015, -0.002 to +0.033).
- The vote is not better: short1200 -0.017 (-0.053 to +0.022), short400 -0.043 (-0.082 to -0.004).
- Shorter answers leave time for more tries, so we also replayed the votes with equal tokens per puzzle. At 1,900, about what a T4 manages
  for 2,000 puzzles, short1200 scores 0.301 and taught 0.295 to 0.300: a tie.
- By type (one try, taught to short1200): scheduling gains (seen 29% to 42%, harder 6% to 20%), seen seating loses (45% to 30%), and harder
  coding stays at 0%. Short solutions suit scheduling, not seating.

**Decision:** neither clearly beats round 2 taught, so it stays our best version.

## Round 4: a tutor that thinks first (28 Dec)

Qwen3-8B thought for up to 4,096 tokens about puzzles that nobody solved in round 2, then wrote a short solution. In 194 minutes on two
GPUs it tried 576 of the 2,230 puzzles. We kept only right write-ups, 256 for taught_think and 254 for short_think.

| Version | Training examples | Seen | Harder | Unseen | One try | Vote over 8 | Tokens per try |
|---|---|---|---|---|---|---|---|
| Round 2 taught | 7,294 | 0.422 | 0.115 | 0.205 | 0.214 | **0.341** (merged: 0.351) | 532 |
| taught_think | 7,550 | 0.427 | 0.113 | 0.239 | **0.227** | 0.336 | 513 |
| short_think | 8,251 | 0.352 | 0.138 | 0.210 | 0.216 | 0.305 | 395 |

- taught_think is a tie: one try +0.013 (-0.002 to +0.028), vote -0.004 (-0.039 to +0.031). With 1,700 tokens per puzzle, about what a T4
  manages for 2,000 puzzles, it scores 0.284 and round 2 taught 0.283 to 0.288.
- Thinking did help the tutor: it solved 21 of 45 scheduling and 45 of 55 seating puzzles. Many were new, but it also solved 7 of 18 and 13 of 16
  that everyone had failed in round 2. But it is slow,
  so the new write-ups are only 3% of the training examples.

**Decision:** round 2 taught stays our best version.

## Voting across versions

The rules count every unmerged adapter, so the base model with three adapters is 1.77B parameters, still under 2.0B. We replayed votes on
the saved tries, with an equal number of tries in every row (24 random draws; `eval/mix_versions.py`).

| Tries from | 4 tries | 8 tries |
|---|---|---|
| Round 2 taught only | 0.284 | 0.325 |
| taught_think only | 0.298 | 0.324 |
| Round 2 taught + taught_think + short1200 | **0.301** (+0.003 to +0.033) | **0.336** (-0.008 to +0.031) |
| All five trained versions | 0.291 | 0.322 |

The three-way mix looks a little better, but it is the best of eight mixes tried on the same 600 puzzles, so part of the gain is luck.
It needs a check on puzzles we haven't used for choosing.

### The check (29 Dec)

Two ways of combining the three versions, each run with the full `solve.py` on 2,000 puzzles on one Kaggle T4, 1,000 of them the labelled
practice puzzles. We fixed the rule first: switch only if the 95% range of the gain is above 0 and the run takes under 110 minutes.

| What runs | Right out of 1,000 | Change against round 2 taught | Tokens per puzzle | Minutes |
|---|---|---|---|---|
| Round 2 taught, merged | 512 | | 1,728 | 105 |
| Three versions take turns voting | 507 | -5 (-28 to +18) | 1,173 | 104 |
| The three adapters averaged into one model | 523 | +11 (-15 to +37) | 1,742 | 105 |

**Decision:** neither passes, so we keep round 2 taught. The gain in the replay is not confirmed. 200 of these puzzles are also in our mock
test; on the other 800, round 2 taught gets 406, taking turns 415 (+11 per 1,000, -16 to +38) and averaging 421 (+19, -10 to +48), so
both ranges still include 0. These puzzles cover only the eight seen types. Taking turns uses a third
fewer tokens because generating with adapters is slower, so fewer tries fit in the time. The code is on the branch `vote-across-versions`.

## Round 5: more of the organisers' solutions, where they help (29 Dec)

The organisers' short solutions had helped direction and blood relations in round 1 and scheduling in round 3. So we took round 4's
taught_think file and swapped its solutions for these types for many more of the organisers' (four1200 also swaps coding).

| Version | Training examples | Seen | Harder | Unseen | One try | Vote over 8 | Tokens per try | Cut off (seen / harder / unseen) |
|---|---|---|---|---|---|---|---|---|
| Round 2 taught | 7,294 | 0.422 | 0.115 | 0.205 | 0.214 | 0.341 | 532 | 10% / 29% / 27% |
| four1200 (1,200 of each of four types) | 11,512 | 0.494 | 0.224 | 0.215 | 0.280 | 0.378 | 405 | 3% / 8% / 26% |
| **three2000** (2,000 of each of three types) | 12,927 | 0.496 | 0.239 | 0.230 | **0.293** | **0.383** | 450 | 6% / 18% / 25% |

three2000's vote scores 0.555 / 0.305 / 0.344. Changes with a 95% range, on the mock test:

| Compared | One try | Vote over 8 |
|---|---|---|
| three2000 against round 2 taught | +0.079 (+0.060 to +0.099) | +0.042 (+0.003 to +0.081) |
| four1200 against round 2 taught | +0.065 (+0.046 to +0.085) | +0.037 (-0.003 to +0.075) |
| three2000 against round 4 taught_think, which differs only in the swapped solutions | +0.066 | +0.047 (+0.007 to +0.089) |
| three2000 against untouched | +0.117 (+0.097 to +0.138) | +0.105 (+0.063 to +0.148) |

The deciding test was fixed before we saw any result: the full `solve.py` on 2,000 puzzles, 1,000 of them the labelled practice puzzles, on
one Kaggle T4. Switch only if the 95% range of the gain is above 0 and the run takes under 110 minutes.

| Version | Right out of 1,000 | Change against round 2 taught | Tries per puzzle | Tokens per puzzle | Minutes |
|---|---|---|---|---|---|
| Round 2 taught | 512 | | 4.0 | 1,728 | 105 |
| four1200 | 606 | +94 (+63 to +126) | 7.2 | 2,118 | 105 |
| **three2000** | **609** | **+97 (+64 to +131)** | 5.4 | 1,941 | 105 |

- Both pass. They are a tie; we submit three2000 because it is slightly ahead on both tests.
- Leaving out the 200 practice puzzles that are also in our mock test, three2000 gets 503 of 800 and round 2 taught 406.
- The gain comes from two types. Of 125 practice puzzles each, direction went from 49 to 102 right and blood relations from 52 to 101. The
  other six types together went from 411 to 406, so they did not change.
- On harder puzzles, direction rose from 12% to 80% (vote over 8). Harder coding is still 0%.
- New types show no clear change: vote 0.344 for both, one try +0.026 (+0.001 to +0.052).
- With 1,728 tokens per puzzle, what round 2 taught used in the full run, three2000's replayed vote scores 0.361 and round 2 taught's 0.280. At its own 1,941 tokens it scores 0.368.
- When all 8 tries agree, 87.5% are right (104 puzzles), against 95% of 40 puzzles for round 2 taught: it agrees far more often, a little less
  reliably.
- Mostly not memorised: no practice or mock test puzzle is in the training file word for word. But blood relations has few possible puzzles:
  38 of its 125 practice puzzles and 7 of its 50 seen mock ones have a training puzzle with the same facts under other names, and 2 direction
  puzzles are a training walk started in another direction. Without those 40 practice puzzles the gain stays: 575 of 960 right against 490, or
  +89 per 1,000 (+56 to +122). Without the 7 mock ones, three2000's vote still scores 0.382 and round 2 taught's 0.340.

**Decision:** three2000 is our entry. Logs: `logs/round5_*/` and `logs/final/`; answers: `logs/mock600_round5_*`.
