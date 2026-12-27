"""Training puzzles picked from two public sets, for variety. Both are CC BY 4.0 and hold answers but no worked solutions.

  python train/public_puzzles.py --udgam train.parquet --nvidia train.jsonl --out data/train/public.jsonl     # needs pyarrow

  https://huggingface.co/datasets/udgamlabs/logic-puzzles              data/train.parquet, revision aa35d6936f4a
  https://huggingface.co/datasets/nvidia/Nemotron-RL-ReasoningGym-v1   data/train.jsonl, revision 83f1d4a13193

Changes we make: only the types listed below, up to 110 puzzles of each, and the request for the answer's format is replaced by the
organisers' wording. Left out on purpose: letter arithmetic, cubes and sorting (our test-only types), types we already have,
yes/no answers (too easy to guess) and answers our scorer can't read.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "eval"), os.path.join(ROOT, "kit")]
from build_mock_test import read_jsonl  # noqa: E402
from check_training_data import same_text  # noqa: E402
from evaluate import ANSWER_FORMAT_HINT, normalize_answer  # noqa: E402

SEED = 11
PER_TYPE = 110
LONGEST_ANSWER = 40  # our answer reader stops at 64 characters
UDGAM = ("balance_scale", "digit_count", "grid_paths", "knight_moves", "shortest_route", "task_schedule", "variable_chain", "water_jugs", "zebra")
NVIDIA = {"aiw": "integer", "base_conversion": "sequence", "caesar_cipher": "sequence", "calendar_arithmetic": None, "family_relationships": "word",
          "gsm_symbolic": "decimal", "leg_counting": "integer", "simple_equations": "integer", "simple_geometry": "integer",
          "spell_backward": "word", "time_intervals": "time", "zebra_puzzles": "name"}  # None: a weekday or a whole number
THEIR_FORMAT = re.compile(r"\s*(?:Answer with (?:a|the) [^.?]*|(?:Respond|Reply) (?:only )?with [^.?]*|Provide only [^.?]*|Return only [^.?]*|"
                          r"Give (?:the result|only) [^.?]*|Do not (?:include|give) [^.?]*)\.")


def puzzle(number, family, question, answer, answer_type, source):
    if len(answer) > LONGEST_ANSWER or not normalize_answer(answer, answer_type):
        return None
    question = THEIR_FORMAT.sub("", question).strip().replace("??", "?")
    question += "" if question.endswith((".", "?")) else "."
    return {"id": f"{family}-{number}", "family": family, "difficulty": 2, "answer_type": answer_type,
            "question": f"{question} {ANSWER_FORMAT_HINT[answer_type]}", "answer": answer, "source": source}


def from_udgam(r):
    if r["family"] not in UDGAM:
        return None
    return puzzle(r["id"].split("-")[-1], r["family"], r["question"], r["answer"], r["answer_type"], "udgamlabs/logic-puzzles (CC BY 4.0)")


def from_nvidia(r):
    family, answer = r["metadata"]["source_dataset"], str(r["answer"])
    if family not in NVIDIA:
        return None
    kind = NVIDIA[family] or ("integer" if answer.isdigit() else "day")
    return puzzle(r["uuid"][:13], family, r["question"], answer, kind, "nvidia/Nemotron-RL-ReasoningGym-v1 (CC BY 4.0)")


def choose(udgam, nvidia, per_type, mock):
    seen, by_type = {same_text(r["question"]) for r in mock}, {}
    for r in filter(None, [*map(from_udgam, udgam), *map(from_nvidia, nvidia)]):
        q = same_text(r["question"])
        if q not in seen:
            seen.add(q)
            by_type.setdefault(r["family"], []).append(r)
    rng, out = random.Random(SEED), []
    for family in sorted(by_type):
        found = by_type[family]
        out += rng.sample(found, min(per_type, len(found)))
    rng.shuffle(out)  # so a run that stops early still covers every type
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--udgam", required=True)
    ap.add_argument("--nvidia", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-type", type=int, default=PER_TYPE)
    args = ap.parse_args()
    import pyarrow.parquet
    rows = choose(pyarrow.parquet.read_table(args.udgam).to_pylist(), read_jsonl(args.nvidia), args.per_type,
                  read_jsonl(os.path.join(ROOT, "data", "mock", "mock_test.jsonl")))
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} puzzles:", dict(sorted(Counter(r["family"] for r in rows).items())))


if __name__ == "__main__":
    main()
