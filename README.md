# Innov-AI-thon: small model, big reasoning

Our entry: a model with at most 2.0B parameters that solves logic and aptitude puzzles.

| Folder | What's in it |
|---|---|
| `solve.py` | Final answering script: vLLM plus voting |
| `eval/` | Mock hidden test, scoring, training-data checker |
| `data/mock/` | The mock test. **Never train on it.** |
| `data/kit/` | Starter kit data (not in git; see Setup) |
| `train/` | Data generators and training scripts |
| `kit/` | Organisers' scripts, unchanged |
| `logs/`, `report/` | Training logs, results table, write-up |

## Setup

1. Clone this repo.
2. Unzip the organisers' starter kit and copy its `data/*.jsonl` files into `data/kit/`.
3. Run `python run_tests.py`. Every line should say `ok`. This needs no GPU and no extra packages.

## Data role: check every training file before sharing it

```
python eval/check_training_data.py data/my_batch.jsonl
```

Each line needs `id, family, difficulty, answer_type, question, answer, solution, source`. The check fails on missing
fields, duplicates, a solution that ends in the wrong answer, puzzles from our mock test, and the three test-only types.

**Test-only types, never generate these for training:** input-output machines (`machine`), cubes and dice (`cubes`),
letter arithmetic (`letters`).

To add the 200 harder puzzles to the mock test (at least 25 from each of the 8 kit types), save them as
`data/mock/harder.jsonl` and run:

```
python eval/build_mock_test.py --harder data/mock/harder.jsonl
```

The seen and unseen puzzles stay exactly the same, so those two scores can still be compared with older runs. The overall
objective can't be: it covers two splits before this step and three after it.

## Run and score a model (Linux with an NVIDIA GPU, such as Kaggle)

On Kaggle: GPU T4, internet on, and this repo uploaded as a **private** dataset. Copy it to `/kaggle/working` first.

```
pip install -r requirements.txt
hf download Qwen/Qwen3-1.7B --local-dir weights/base
python solve.py --input data/mock/mock_inputs.jsonl --output-dir out/ --weights-dir weights/
python kit/validate.py out/predictions.csv data/mock/mock_inputs.jsonl out/generations.jsonl
python eval/score.py out/ --name "untouched Qwen3-1.7B"
```

A trained LoRA adapter goes in `weights/adapter/`. `score.py` adds a row to `report/results.csv` and saves every wrong
answer, with the model's working, to `out/wrong.jsonl`.

To time a full-size run of 2,000 puzzles (it must stay under 120 minutes; we aim for 90):

```
cat data/kit/dev.jsonl data/kit/dev_unlabeled.jsonl > timing.jsonl
python solve.py --input timing.jsonl --output-dir out_timing/ --weights-dir weights/
```

If vLLM won't start, `kit/solve_original.py` takes the same arguments. It is slower and doesn't vote.

## How voting works

Each puzzle is asked 4 times. If all four answers agree, that's the answer. Otherwise the model is asked 4 more times, up to
16, until the leading answer can't be caught. The script compares only the model's own answers and never inspects the
puzzle. It starts no batch that would run past 105 minutes, and it saves after every batch, so a crash keeps the answers so far.

## Rules to remember

- Don't use Claude or ChatGPT answers as training data.
- Don't publish the weights before the deadline (29 Dec 2026, 11:59 PM IST).
- Training and `solve.py` must use the same system prompt. The tests check this.
- List every dataset and model we use here.

## Datasets and models used

- Organisers' starter kit (training and dev puzzles)
- Qwen3-1.7B, Apache-2.0
- Mock test: 200 kit dev puzzles plus 200 from our own generators in `eval/test_only_puzzles.py`

The code in `eval/`, `tests/` and `solve.py` was written with Claude Code.
