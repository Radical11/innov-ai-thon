"""Round 4: a tutor that thinks first. It reasons at length about tough puzzles, then we train only on its short write-up.

  python train/thinking_teacher.py pool   --out data/train/round4/pool.jsonl
  python train/thinking_teacher.py sample --pool data/train/round4/pool.jsonl --weights-dir weights/ --out runs/think0.jsonl --shard 0/2 --minutes 225
  python train/thinking_teacher.py select --pool data/train/round4/pool.jsonl --samples runs/think*.jsonl --tokenizer weights/base \
         --rows data/train/round2/train_taught.jsonl.gz --out runs/train_taught_think.jsonl

In round 2 the tutor (Qwen3-8B) answered directly, in at most 768 tokens. It never solved the hardest puzzles: 6 of its 568 tries on
level 3 scheduling were right. Here it may think for up to 4,096 tokens. The thinking is thrown away; what our model learns from is the
solution the tutor writes afterwards, if its answer is right and it is short enough for our model's 1,024-token limit.

1. pool: puzzles that neither our model nor the round 2 tutor solved, plus new level 3 puzzles. None are in our mock test.
2. sample: one try per puzzle, one shard per GPU, until the time is up.
3. select: adds one right write-up per puzzle to an existing training file.
"""
from __future__ import annotations

import argparse
import gzip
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
from self_teach import GUESSABLE, KIT, MIN_TOKENS, SMALL_COUNTS, is_right, write_jsonl  # noqa: E402

SEED = 13
PER_UNSOLVED_TYPE = 70   # so that no single type fills the pool
PER_KIT_TYPE = 120       # new level 3 puzzles from each of the organisers' types
NEW = 440                # our own generator's puzzles, before keeping only level 3
THINK_TOKENS = 4096
WRITE_TOKENS = 768       # the same limit as rounds 1 and 2
LONGEST = 1000           # puzzle + solution, in tokens; rounds 1 to 3 trained on up to 1,075 (with the prompt) without running out of memory
CHUNK = 96
THINKING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}  # Qwen3's advice for thinking mode
CLOSE = "\n\nNow I'll write a short, clear solution that goes step by step straight to the answer.\n</think>\n\n"


def read_rows(path):
    """Kaggle unpacks .gz files when a dataset is uploaded, so accept the file with or without that ending."""
    if not os.path.exists(path) and path.endswith(".gz"):
        path = path[:-3]
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def tough_puzzles(tried, solved, kit, used, mock):
    """`tried` were asked in round 2, `solved` are the ids with a good solution, `used` are rows any round has trained on."""
    rng, by_type, pool = random.Random(SEED), {}, []
    for r in tried:
        if r["id"] not in solved:
            by_type.setdefault(r["family"], []).append(r)
    for family in sorted(by_type):
        rows = by_type[family]
        pool += rng.sample(rows, min(PER_UNSOLVED_TYPE, len(rows)))
    banned = {same_text(r["question"]) for r in [*mock, *tried, *used]}
    for family in sorted({r["family"] for r in kit}):
        found = {same_text(r["question"]): r for r in kit if r["family"] == family and r["difficulty"] == 3}
        found = [r for q, r in sorted(found.items()) if q not in banned]
        pool += [{**r, "source": KIT} for r in rng.sample(found, min(PER_KIT_TYPE, len(found)))]
    pool += [r for r in new_puzzles.make(NEW, seed=SEED) if r["difficulty"] == 3 and same_text(r["question"]) not in banned]
    rng.shuffle(pool)  # stopping early then leaves out a bit of everything
    return pool


def think_then_write(sampler, questions, seed):
    """[(write-up, its tokens, tokens of thinking, did the thinking end by itself), ...]"""
    from vllm import SamplingParams

    starts = [sampler.tok.apply_chat_template([{"role": "system", "content": solve.SYSTEM}, {"role": "user", "content": q}],
                                              tokenize=False, add_generation_prompt=True, enable_thinking=True) for q in questions]
    ask = lambda texts, **kw: [r.outputs[0] for r in sampler.llm.generate(  # noqa: E731
        [{"prompt_token_ids": sampler.tok(t, add_special_tokens=False)["input_ids"]} for t in texts], SamplingParams(seed=seed, **THINKING, **kw), use_tqdm=False)]
    thoughts = ask(starts, max_tokens=THINK_TOKENS, stop=["</think>"])
    writeups = ask([s + t.text.rstrip() + CLOSE for s, t in zip(starts, thoughts)], max_tokens=WRITE_TOKENS)
    return [(w.text.strip(), len(w.token_ids), len(t.token_ids), t.finish_reason == "stop") for t, w in zip(thoughts, writeups)]


def ask_all(rows, answer, out, minutes, clock=time.time, chunk=CHUNK):
    """Ask about every puzzle in batches, and don't start a batch that would probably end after the time is up."""
    began, slowest = clock(), 0.0
    for i in range(0, len(rows), chunk):
        start, batch = clock(), rows[i:i + chunk]
        if i and start - began + slowest > minutes * 60:
            print(f"time is up at puzzle {i} of {len(rows)}", flush=True)
            return
        right = 0
        for r, (text, n, thought, finished) in zip(batch, answer([r["question"] for r in batch], SEED + i)):
            right += is_right(r, text)
            out.write(json.dumps({"id": r["id"], "n_tokens": n, "thinking_tokens": thought, "finished_thinking": finished, "text": text}, ensure_ascii=False) + "\n")
        out.flush()
        slowest = max(slowest, clock() - start)
        print(f"{i + len(batch)}/{len(rows)} puzzles, {right}/{len(batch)} right, {clock() - start:.0f}s", flush=True)


def usable(row, g, length):
    """The write-up, cut after its answer line, or None. `length` counts the tokens of a text."""
    if not is_right(row, g["text"]) or not MIN_TOKENS <= g["n_tokens"] < WRITE_TOKENS or "think>" in g["text"]:
        return None
    if not g["finished_thinking"] and (row["answer_type"] in GUESSABLE or row["family"] in SMALL_COUNTS):
        return None  # it was still unsure and the answer is easy to guess, so it may be luck
    last = list(solve.ANSWER_RE.finditer(g["text"]))[-1]
    text = g["text"][:last.end()].strip()
    return text if is_right(row, text) and length(row["question"] + text) <= LONGEST else None


def add_writeups(rows, pool, gens, length):
    by_id, have, out = {r["id"]: r for r in pool}, {r["id"] for r in rows}, []
    for g in gens:
        r = by_id[g["id"]]
        text = None if r["id"] in have else usable(r, g, length)
        if text:
            have.add(r["id"])
            out.append({**r, "solution": text, "source": f"{r['source']}; solution written by Qwen3-8B after thinking"})
    return rows + out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    p, s, c = (sub.add_parser(x) for x in ("pool", "sample", "select"))
    p.add_argument("--kit", default=os.path.join(ROOT, "data", "kit", "train.jsonl"))
    s.add_argument("--weights-dir", required=True)
    s.add_argument("--shard", default="0/1")
    s.add_argument("--minutes", type=float, default=225)
    s.add_argument("--limit", type=int, default=10**9)
    c.add_argument("--samples", nargs="+", required=True)
    c.add_argument("--rows", required=True, help="the training file to add to")
    c.add_argument("--tokenizer", required=True)
    for x in (s, c):
        x.add_argument("--pool", required=True)
    for x in (p, s, c):
        x.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.step == "pool":
        data = os.path.join(ROOT, "data")
        tried = read_rows(os.path.join(data, "train", "pool.jsonl")) + read_rows(os.path.join(data, "train", "public.jsonl"))
        taught = read_rows(os.path.join(data, "train", "round2", "train_taught.jsonl.gz"))
        used = taught + read_rows(os.path.join(data, "train", "round3", "train_short1200.jsonl.gz"))
        rows = tough_puzzles(tried, {r["id"] for r in taught}, read_jsonl(args.kit), used, read_jsonl(os.path.join(data, "mock", "mock_test.jsonl")))
        write_jsonl(args.out, rows)
        print(f"{len(rows)} puzzles:", dict(Counter(r["family"] for r in rows)))
    elif args.step == "sample":
        shard, shards = map(int, args.shard.split("/"))
        rows = read_jsonl(args.pool)[shard::shards][:args.limit]
        sampler = solve.VllmSampler(args.weights_dir)
        with open(args.out, "w", encoding="utf-8") as f:
            ask_all(rows, lambda questions, seed: think_then_write(sampler, questions, seed), f, args.minutes)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        pool, gens, rows = read_jsonl(args.pool), [g for path in args.samples for g in read_jsonl(path)], read_rows(args.rows)
        out = add_writeups(rows, pool, gens, lambda text: len(tok(text)["input_ids"]))
        write_jsonl(args.out, out)
        by_id = {r["id"]: r for r in pool}
        tried, right = Counter(by_id[g["id"]]["family"] for g in gens), Counter(by_id[g["id"]]["family"] for g in gens if is_right(by_id[g["id"]], g["text"]))
        kept = Counter(r["family"] for r in out[len(rows):])
        print("by type: right / tried, kept")
        for f, n in sorted(tried.items()):
            print(f"  {f:20s} {right[f]}/{n}, {kept[f]}")
        print(f"thinking ended by itself in {sum(g['finished_thinking'] for g in gens)}/{len(gens)} tries, "
              f"{sum(g['thinking_tokens'] for g in gens) / max(1, len(gens)):.0f} tokens of thinking on average")
        print(f"{len(rows)} rows + {len(out) - len(rows)} write-ups = {len(out)} rows")


if __name__ == "__main__":  # needed: vLLM starts helper processes that import this file
    main()
