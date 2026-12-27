"""Build training data from the model's own correct solutions.

  python train/self_teach.py pool   --out runs/pool.jsonl
  python train/self_teach.py sample --pool runs/pool.jsonl --weights-dir weights/ --out runs/samples0.jsonl --shard 0/2 --minutes 120
  python train/self_teach.py select --pool runs/pool.jsonl --samples runs/samples*.jsonl --out data/train/

1. pool: an even mix of organisers' puzzles and our new types (train/new_puzzles.py), leaving out everything in our mock test.
2. sample: the model tries each puzzle 4 times, then up to 8 more where it has fewer than 2 good solutions. One shard per GPU.
3. select: keep its 2 shortest right solutions per puzzle. Two files come out:
   train_own.jsonl    only the model's own solutions
   train_mixed.jsonl  the same, plus the organisers' solution to each of their puzzles where the model had none

Round 2 adds a teacher: `sample` again with Qwen3-8B as --weights-dir and `--unsolved-by` our model's samples, then `select --teacher`.
A third file comes out:
   train_taught.jsonl the model's own solutions, plus the teacher's right ones where the model had none
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("train", "eval", "kit", "")]

import new_puzzles  # noqa: E402
import solve  # noqa: E402
from build_mock_test import read_jsonl  # noqa: E402
from check_training_data import same_text  # noqa: E402
from evaluate import normalize_answer  # noqa: E402

KIT = "organisers' train.jsonl"
SEED = 7
ROUND, ROUNDS = 4, 3     # tries per round, most rounds
KEEP = 2                 # solutions kept per puzzle
MAX_TOKENS = 768         # shorter than the contest's 1,024: 92% of the untouched model's right answers fit, and we want short ones
MIN_TOKENS = 40          # less than this shows no working
GUESSABLE = ("name", "word", "day", "direction")  # few possible answers, so one right try may be luck
SMALL_COUNTS = ("knights", "conditions", "aiw", "knight_moves", "water_jugs")  # the same for these types, whose answers are small numbers
CHUNK = 256


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def choose_puzzles(kit, per_kit_type, per_new_type, mock):
    rng, pool = random.Random(SEED), []
    banned = {same_text(r["question"]) for r in mock}
    for family in sorted({r["family"] for r in kit}):
        for level, share in ((1, 0.2), (2, 0.35), (3, 0.45)):
            found = {same_text(r["question"]): r for r in kit if r["family"] == family and r["difficulty"] == level}
            found = [r for q, r in sorted(found.items()) if q not in banned]
            pool += [{**r, "source": KIT} for r in rng.sample(found, round(per_kit_type * share))]
    pool += new_puzzles.make(per_new_type * len(new_puzzles.FAMILIES), seed=SEED)
    rng.shuffle(pool)
    return pool


def is_right(row, text):
    want = normalize_answer(row["answer"], row["answer_type"])
    return normalize_answer(solve.extract_answer(text), row["answer_type"]) == want


def good_solutions(row, tries):
    """The shortest right solutions, or none if the right answer looks like luck."""
    right = [t for t in tries if is_right(row, t["text"])]
    if (row["answer_type"] in GUESSABLE or row["family"] in SMALL_COUNTS) and len(right) < 0.4 * len(tries):
        return []
    out = []
    for t in sorted(right, key=lambda t: t["n_tokens"]):
        last = list(solve.ANSWER_RE.finditer(t["text"]))[-1]
        text = t["text"][:last.end()].strip()  # nothing after the answer line
        copy = same_text(text) in map(same_text, out)  # the same words with other spacing, as check_training_data sees it
        if MIN_TOKENS <= t["n_tokens"] < MAX_TOKENS and not copy and is_right(row, text):
            out.append(text)
    return out[:KEEP]


def still_needed(rows, gens):
    return [r for r in rows if len(good_solutions(r, gens.get(r["id"], []))) < KEEP]


def training_files(rows, gens):
    own, extra = [], []
    for r in rows:
        texts = good_solutions(r, gens.get(r["id"], []))
        own += [{**r, "solution": t, "source": f"{r['source']}; solution written by Qwen3-1.7B"} for t in texts]
        if not texts and r["source"] == KIT:
            extra.append({**r, "source": f"{r['source']}; organisers' solution"})
    return own, own + extra


def add_teacher(rows, own, gens):
    solved = {r["id"] for r in own}
    return own + [{**r, "solution": t, "source": f"{r['source']}; solution written by Qwen3-8B"}
                  for r in rows if r["id"] not in solved for t in good_solutions(r, gens.get(r["id"], []))]


def read_samples(paths):
    gens = {}
    for path in paths:
        for g in read_jsonl(path):
            gens.setdefault(g["id"], []).append(g)
    return gens


def sample(args):
    solve.MAX_NEW_TOKENS = MAX_TOKENS
    shard, shards = map(int, args.shard.split("/"))
    solved, gens, stop = read_samples(args.unsolved_by), {}, time.time() + args.minutes * 60
    rows = [r for r in read_jsonl(args.pool) if not good_solutions(r, solved.get(r["id"], []))][shard::shards]
    model = solve.VllmSampler(args.weights_dir)
    with open(args.out, "w", encoding="utf-8") as f:
        for number in range(args.rounds):
            todo, began = still_needed(rows, gens), time.time()
            for i in range(0, len(todo), CHUNK):
                if time.time() > stop:
                    print(f"time is up in round {number + 1} at puzzle {i} of {len(todo)}", flush=True)
                    return
                batch = todo[i:i + CHUNK]
                for r, replies in zip(batch, model.sample([r["question"] for r in batch], ROUND, SEED + 100 * number + shard)):
                    for text, n in replies:
                        gens.setdefault(r["id"], []).append({"text": text, "n_tokens": n})
                        f.write(json.dumps({"id": r["id"], "n_tokens": n, "text": text}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"round {number + 1}: {i + len(batch)}/{len(todo)} puzzles, {time.time() - began:.0f}s", flush=True)
    print(f"done: {len(rows) - len(still_needed(rows, gens))}/{len(rows)} puzzles have {KEEP} good solutions", flush=True)


def select(args):
    rows, gens = read_jsonl(args.pool), read_samples(args.samples)
    own, mixed = training_files(rows, gens)
    write_jsonl(os.path.join(args.out, "train_own.jsonl"), own)
    write_jsonl(os.path.join(args.out, "train_mixed.jsonl"), mixed)
    total, solved = Counter(r["family"] for r in rows), Counter(r["family"] for r in {r["id"]: r for r in own}.values())
    print("puzzles with a good solution, by type")
    for family in sorted(total, key=lambda x: solved[x] / total[x]):
        tried = [is_right(r, t["text"]) for r in rows if r["family"] == family for t in gens.get(r["id"], [])[:ROUND]]
        print(f"  {family:11s} {solved[family]}/{total[family]}   first tries right: {sum(tried) / max(1, len(tried)):.0%}")
    print(f"train_own: {len(own)} rows   train_mixed: {len(mixed)} rows")
    if args.teacher:
        asked = read_samples(args.teacher)
        taught = add_teacher(rows, own, asked)
        write_jsonl(os.path.join(args.out, "train_taught.jsonl"), taught)
        tried, helped = (Counter(r["family"] for r in rows if r["id"] in ids) for ids in (set(asked), {r["id"] for r in taught[len(own):]}))
        print("puzzles only the teacher solved, out of those it tried:", ", ".join(f"{f} {helped[f]}/{n}" for f, n in sorted(tried.items())))
        print(f"train_taught: {len(taught)} rows")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("pool")
    p.add_argument("--kit", default=os.path.join(ROOT, "data", "kit", "train.jsonl"))
    p.add_argument("--per-kit-type", type=int, default=180)
    p.add_argument("--per-new-type", type=int, default=130)
    s = sub.add_parser("sample")
    s.add_argument("--weights-dir", required=True)
    s.add_argument("--shard", default="0/1")
    s.add_argument("--minutes", type=float, default=120)
    s.add_argument("--rounds", type=int, default=ROUNDS)
    s.add_argument("--unsolved-by", nargs="+", default=[], help="samples files: skip puzzles they already hold a good solution to")
    c = sub.add_parser("select")
    c.add_argument("--samples", nargs="+", required=True)
    c.add_argument("--teacher", nargs="+", default=[], help="the teacher's samples files")
    for x in (s, c):
        x.add_argument("--pool", required=True)
    for x in (p, s, c):
        x.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.step == "pool":
        rows = choose_puzzles(read_jsonl(args.kit), args.per_kit_type, args.per_new_type, read_jsonl(os.path.join(ROOT, "data", "mock", "mock_test.jsonl")))
        write_jsonl(args.out, rows)
        print(f"{len(rows)} puzzles:", dict(Counter(r["family"] for r in rows)))
    else:
        {"sample": sample, "select": select}[args.step](args)


if __name__ == "__main__":  # needed: vLLM starts helper processes that import this file
    main()
