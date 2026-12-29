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

## The submitted weights, and how to rebuild them

Our entry is Qwen3-1.7B with one LoRA adapter merged in (round 5 **three2000**): 1,720,574,976 parameters, no separate adapter. We trained it
on 12,927 short, correct solutions: 5,515 of the model's own, 1,412 by Qwen3-8B, and 6,000 of the
organisers' own for scheduling, direction and blood relations. Qwen3-8B's are for puzzles our model had no good solution to, plus 113 new level 3
puzzles from round 4 (182 were written after thinking first, in round 4).

| Step | How | Time |
|---|---|---|
| Rebuild only the weights, from the saved training file | `train/kaggle_final_weights.ipynb` | 3.5 hours of training on one T4 |
| Rebuild everything, training file included | `train/kaggle_round2.ipynb`, `train/kaggle_round4.ipynb`, then the commands below and `train/kaggle_final_weights.ipynb` | 8.7 + 7.0 hours on two T4s, then 3.5 on one |

Settings, loss log, hardware, GPU hours and SHA-256 are in `logs/final/`. GPU training isn't exact to the last bit, so a rebuilt file can have
a different hash.

To check where the training file came from, no GPU needed: every try it was picked from is saved (`data/train/round2/tries/` and
`logs/round4_tutor_tries.jsonl.gz`), and these steps lead to the file we trained on. (Making the tries again gives a similar file, not the
same one: the teacher stops after a set time, wherever it is.) The middle step needs the `transformers` package and Qwen3-1.7B's tokenizer.

```
gunzip -k data/train/round2/tries/*.gz
cat data/train/pool.jsonl data/train/public.jsonl > pool2.jsonl
python train/self_teach.py select --pool pool2.jsonl --samples data/train/round2/tries/samples*.jsonl --teacher data/train/round2/tries/teacher*.jsonl --out rebuilt/

gunzip -k logs/round4_tutor_tries.jsonl.gz
python train/thinking_teacher.py select --pool data/train/round4/pool.jsonl --samples logs/round4_tutor_tries.jsonl --tokenizer weights/base --rows rebuilt/train_taught.jsonl --out rebuilt/train_taught_think.jsonl

python train/short_solutions.py --rows rebuilt/train_taught_think.jsonl --types scheduling direction blood --per-type 2000 --out rebuilt/train_three2000.jsonl
```

The notebooks and commands use the files saved in this repo. To train on newly made tries instead: put round 2's `samples*.jsonl` and
`teacher*.jsonl` in `data/train/round2/tries/` and its `train_taught.jsonl`, gzipped, in `data/train/round2/`, then run round 4. Join its `think0.jsonl` and
`think1.jsonl` into `logs/round4_tutor_tries.jsonl`, run the commands above, and gzip the result over `data/train/round5/train_three2000.jsonl.gz`. The number
of rows will differ, so change the 12,927 check in `train/kaggle_final_weights.ipynb`.

**Download the submitted weights:** [innov-ai-thon-weights-2 on Kaggle](https://www.kaggle.com/datasets/radical1/innov-ai-thon-weights-2),
version 1, 3.4 GB. It is public, so no account access is needed from us.

**To run the submitted weights:** the download is already a weights folder, so pass it to `solve.py` as `--weights-dir`. It must contain
`base/model.safetensors` with SHA-256 `d7a03ab11f8d56df3d7b5e7051339f9033ec51a30e18d03dc8c9faa645a97a6f`, and no `adapter/` folder.

## Data role: check every training file before sharing it

```
python eval/check_training_data.py data/my_batch.jsonl
```

Each line needs `id, family, difficulty, answer_type, question, answer, solution, source`. The check fails on missing
fields, duplicates, a solution that ends in the wrong answer, puzzles from our mock test, and the three test-only types.

**Test-only types, never generate these for training:** input-output machines (`machine`), cubes and dice (`cubes`),
letter arithmetic (`letters`).

The mock test has 600 puzzles: 200 seen, 200 unseen and 200 harder. The harder ones (`eval/harder_puzzles.py`) are our own guess
at what the organisers mean by harder: more people, more steps and longer chains than difficulty 3. Nobody trains on them.
Runs from before 27 December, 3 PM have no harder score, so compare their seen and unseen scores but not their objective.

`eval/kaggle_baseline.ipynb` scores the untouched model on all 600, with 8 tries each.

## Train (round 1): the model learns from its own correct solutions

**Easiest: `train/kaggle_round1.ipynb`** on Kaggle, set up like the test notebook below. It rehearses the whole chain on 24
puzzles, then does the real run (4.6 hours on T4 x2). The steps:

1. `train/new_puzzles.py`: 11 puzzle types that aren't in the organisers' data (truth-tellers, rankings, syllogisms and so on).
   Each puzzle has exactly one right answer, worked out by code or by trying every possibility.
2. `train/self_teach.py pool`: 180 puzzles from each organisers' type and 130 from each new one, saved in `data/train/pool.jsonl`.
3. `train/self_teach.py sample` and `select`: the untouched model tries each puzzle up to 12 times, and we keep its 2 shortest
   right solutions. Right answers that look like luck are dropped. The files we trained on are in `data/train/round1/`.
4. `train/train_lora.py`: the organisers' training script with fixed seeds: 0 for the adapter's start and the data order, 42 for the batches.
5. `eval/quick_test.py`: 8 tries on every mock puzzle. Compare the "one try" numbers; votes are noisier.

## Train (round 2): a bigger teacher fills the gaps

**`train/kaggle_round2.ipynb`** on Kaggle, with this repo attached (8.7 hours on T4 x2). The files we trained on are in
`data/train/round2/`. New compared with round 1:

1. `train/public_puzzles.py`: 2,160 puzzles of 21 more types from two public sets, saved in `data/train/public.jsonl`.
2. Qwen3-8B (`Qwen/Qwen3-8B-AWQ`, Apache 2.0) tries the puzzles our model has no good solution to, up to 8 times each. Only right
   solutions are kept, and the model we submit is still Qwen3-1.7B alone.
3. Two versions are trained: **own** (only our model's solutions) and **taught** (plus the teacher's). Their difference shows what the
   teacher adds, and round 2's own against round 1's own shows what the public puzzles add.

Puzzle credits: [udgamlabs/logic-puzzles](https://huggingface.co/datasets/udgamlabs/logic-puzzles) and
[nvidia/Nemotron-RL-ReasoningGym-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-ReasoningGym-v1), both
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We picked some types and reworded how the answer is asked for.

## Train (round 3): shorter solutions where the model runs out of space

**`train/kaggle_round3.ipynb`** on Kaggle, with this repo attached (4.5 hours on T4 x2). It starts from round 2's best training file and
swaps the long solutions for scheduling, coding and seating for the organisers' short ones (`train/short_solutions.py`). Two versions,
**short400** and **short1200**, use 400 and 1,200 puzzles of each type. The files are in `data/train/round3/`.

## Train (round 4): a tutor that thinks first

**`train/kaggle_round4.ipynb`** on Kaggle, with this repo attached (7.0 hours on T4 x2). In round 2 the tutor answered directly and
couldn't solve the toughest puzzles. Here Qwen3-8B first thinks for up to 4,096 tokens, then writes a short solution, and we train only on
right write-ups (`train/thinking_teacher.py`). The 2,230 puzzles are in `data/train/round4/pool.jsonl`: ones nobody solved in round 2, plus new
level 3 puzzles. Two versions, **taught_think** and **short_think**, add the same write-ups to round 2's **taught** and round 3's **short400**;
the files are in `data/train/round4/`.

## Train (round 5): more of the organisers' solutions, where they help

**`train/kaggle_round5.ipynb`** on Kaggle, with this repo and `timing.jsonl` (see below) attached (about 7 hours on T4 x2). The organisers' short
solutions helped direction and blood relations in round 1 and scheduling in round 3, so round 4's **taught_think** file gets many more of them
(`train/short_solutions.py --types`). Two versions, **four1200** and **three2000**; the files are in `data/train/round5/`.

**three2000** is our entry: it got 609 of 1,000 labelled practice puzzles right, against 512 for round 2 **taught**. Results of all rounds:
`report/training_rounds.md`.

## Side tests

None of these are in our entry.

- A model that loops its layers: `report/looped_model_ouro.md`
- Letting the model judge its own tries, or finish the ones that ran out of space: `report/judging_test.md`
- Voting across three earlier versions, or averaging them: neither clearly beat round 2 **taught** on 1,000 practice puzzles. Results are in
  `report/training_rounds.md`, the replay is `eval/mix_versions.py`, and the code is on the branch `vote-across-versions`

## Run and score a model (Linux with an NVIDIA GPU, such as Kaggle)

**Easiest: `eval/kaggle_test.ipynb`.** Upload this repo to Kaggle as a **private** dataset, import the notebook, attach the
dataset, choose GPU T4 x2 and turn internet on, then Save & Run All. It installs the organisers' versions, tries 20 puzzles,
then runs and scores the whole mock test. Kaggle may keep it queued for a while (our first run waited over two hours).

Or by hand:

```
pip install -r requirements.txt
hf download Qwen/Qwen3-1.7B --local-dir weights/base
python solve.py --input data/mock/mock_inputs.jsonl --output-dir out/ --weights-dir weights/
python kit/validate.py out/predictions.csv data/mock/mock_inputs.jsonl out/generations.jsonl
python eval/score.py out/ --name "untouched Qwen3-1.7B"
```

A trained LoRA adapter goes in `weights/adapter/`. `score.py` adds a row to `report/results.csv` and saves every wrong
answer, with the model's working, to `out/wrong.jsonl`.

To time a full-size run of 2,000 puzzles (it must stay under 120 minutes; `solve.py` stops itself at 105):

```
cat data/kit/dev.jsonl data/kit/dev_unlabeled.jsonl > timing.jsonl
python solve.py --input timing.jsonl --output-dir out_timing/ --weights-dir weights/
```

If vLLM won't start, `kit/solve_original.py` takes the same arguments. It is slower and doesn't vote.

## How voting works

Every puzzle is asked twice first, so they all have an answer early. Puzzles whose answers disagree then get up to 8 tries, two at a
time. If time is left, puzzles whose first 2 answers agreed are asked twice more, and undecided ones go on up to 16 tries. A puzzle
is decided when 4 answers all agree, or when the leading answer can't be caught. The script compares only the model's own answers and never inspects the puzzle. It aims to start nothing that
would run past 105 minutes, and it saves after every batch, so a crash keeps the answers so far.

What we measured, and why it works this way: `report/baseline_and_voting.md`.

## Rules to remember

- Don't use Claude or ChatGPT answers as training data.
- Don't publish the weights before the deadline (29 Dec 2026, 11:59 PM IST).
- Training and `solve.py` must use the same system prompt. The tests check this.
- List every dataset and model we use here.

## Datasets and models used

- Organisers' starter kit (training and dev puzzles)
- Qwen3-1.7B, Apache-2.0
- Qwen3-8B-AWQ, Apache-2.0: teacher in rounds 2 and 4. It wrote some of the training solutions and is never used at test time
- udgamlabs/logic-puzzles and nvidia/Nemotron-RL-ReasoningGym-v1, CC BY 4.0: training puzzles from round 2 on
- Ouro-1.4B-Thinking, Apache-2.0: side test only, not in our entry (`report/looped_model_ouro.md`)
- Mock test, never trained on: 200 kit dev puzzles, 200 from `eval/test_only_puzzles.py` and 200 from `eval/harder_puzzles.py`

The code outside `kit/`, including the puzzle generators in `train/`, was written with Claude Code (Claude Opus 5.6). No solution in the
training data was written by Claude.
