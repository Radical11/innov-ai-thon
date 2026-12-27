# Side test: looped model Ouro-1.4B-Thinking (27 Dec 2026)

Ouro passes its text through the same 24 layers four times, so 1.43B parameters do the work of a deeper model. We compared it,
untouched, with untouched Qwen3-1.7B on the same 40 mock-test puzzles (20 seen, 20 unseen), one try each, same prompt, same
1,024-token limit, each with its authors' suggested sampling.

| Model | Seen (of 20) | Unseen (of 20) | Total (of 40) | No answer | Tokens per try |
|---|---|---|---|---|---|
| Ouro | 3 | 3 | 6 | 50% | 563 |
| Ouro, thinking switched on | 1 | 0 | 1 | 92% | 992 |
| Qwen3-1.7B, first try | 7 | 5 | 12 | 20% | 459 |
| Qwen3-1.7B, average try | 6.0 | 3.5 | 9.5 | 19% | 465 |

- **Why it loses:** it reasons too long. 20 of 40 tries hit the token limit, and 37 of 40 with thinking on.
- **With thinking off,** the other failure is guessing: 16 of 40 tries gave an answer in under 20 tokens with no working.
- **Speed:** 40 tries took 25 minutes on a laptop RTX 5060 (two at a time, plain transformers). vLLM 0.32 doesn't support Ouro.
- **How sure are we?** Thinking on against Qwen's first try is clear (Qwen alone was right on 11 puzzles, Ouro alone on 0). Thinking
  off is weaker evidence (7 against 1), and Qwen's first tries were a little lucky.

**Decision:** stay with Qwen3-1.7B. This tests the untouched model only; training Ouro to answer briefly might change the result,
but the missing vLLM support would remain.

Repeat it with `eval/try_ouro.py`. Answers: `logs/mock40_ouro.generations.jsonl.gz` and `logs/mock40_ouro_think.generations.jsonl.gz`.
