"""Round 3: swap the long solutions for the types that run out of space for the organisers' short ones.

  python train/short_solutions.py --rows data/train/round2/train_taught.jsonl.gz --per-type 400 --out data/train/round3/train_short400.jsonl

Our best model (round 2 "taught") is cut off at 1,024 tokens in 56% to 83% of its tries on harder scheduling, coding and seating
puzzles. The organisers' solutions to these types are step-by-step and mostly 120 to 400 tokens long. Rows of every other type stay as they are.

Round 5 uses the same swap with other types (--types): those that gained most from the organisers' solutions in rounds 1 and 3.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("train", "eval", "kit", "")]

from build_mock_test import read_jsonl  # noqa: E402
from check_training_data import same_text  # noqa: E402
from self_teach import KIT, write_jsonl  # noqa: E402

TYPES = ("scheduling", "coding", "seating")
LEVELS = ((1, 0.2), (2, 0.35), (3, 0.45))  # the same shares as rounds 1 and 2
MAX_CHARS = 2000                           # about 500 tokens for scheduling, the wordiest type
SEED = 9


def swap(rows, kit, per_type, mock, types=TYPES):
    if set(types) - {r["family"] for r in kit}:
        raise ValueError(f"no such type in the organisers' data: {set(types) - {r['family'] for r in kit}}")
    rng, banned = random.Random(SEED), {same_text(r["question"]) for r in mock}
    out = [r for r in rows if r["family"] not in types]
    for family in types:
        for level, share in LEVELS:
            found = {}
            for r in kit:
                if (r["family"], r["difficulty"]) == (family, level) and len(r["solution"]) <= MAX_CHARS:
                    found.setdefault(same_text(r["question"]), r)
            found = [r for q, r in sorted(found.items()) if q not in banned]
            rng.shuffle(found)  # shuffled in full, so a larger --per-type only adds puzzles
            out += [{**r, "source": f"{KIT}; organisers' solution"} for r in found[:round(per_type * share)]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--kit", default=os.path.join(ROOT, "data", "kit", "train.jsonl"))
    ap.add_argument("--per-type", type=int, required=True)
    ap.add_argument("--types", nargs="+", default=TYPES)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with (gzip.open if args.rows.endswith(".gz") else open)(args.rows, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    out = swap(rows, read_jsonl(args.kit), args.per_type, read_jsonl(os.path.join(ROOT, "data", "mock", "mock_test.jsonl")), args.types)
    write_jsonl(args.out, out)
    print(f"{len(rows)} rows in, {len(out)} out")


if __name__ == "__main__":
    main()
