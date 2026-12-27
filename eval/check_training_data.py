"""Check a training file before anyone trains on it.

  python eval/check_training_data.py data/batch1.jsonl

Fails on missing fields, duplicates, wrong final answers, test-only puzzle types and leaks from our mock test.
"""
from __future__ import annotations

import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "eval"), os.path.join(ROOT, "kit"), ROOT]

from build_mock_test import read_jsonl  # noqa: E402
from evaluate import normalize_answer  # noqa: E402
from solve import extract_answer  # noqa: E402
from test_only_puzzles import FAMILIES  # noqa: E402

TEST_ONLY_FAMILIES = sorted(FAMILIES)
FIELDS = ("id", "family", "difficulty", "answer_type", "question", "answer", "solution", "source")


def same_text(question):
    return " ".join(question.lower().split())


def find_problems(rows, mock_rows):
    problems, seen, ids, mock = [], set(), {}, {same_text(r["question"]) for r in mock_rows}
    for n, r in enumerate(rows, 1):
        missing = [k for k in FIELDS if r.get(k) in (None, "")]
        if missing:
            problems.append(f"line {n}: missing {', '.join(missing)}")
            continue
        q = same_text(r["question"])
        if q in mock:
            problems.append(f"line {n}: this puzzle is in our mock test")
        if r["family"] in TEST_ONLY_FAMILIES:
            problems.append(f"line {n}: '{r['family']}' is a test-only puzzle type")
        copy = (q, same_text(r["solution"]))  # several different solutions to one puzzle (same id) are fine
        if copy in seen or any(i != r["id"] for i in ids.get(q, ())):
            problems.append(f"line {n}: duplicate question")
        seen.add(copy)
        ids.setdefault(q, []).append(r["id"])
        want = normalize_answer(r["answer"], r["answer_type"])
        if not want:
            problems.append(f"line {n}: answer {r['answer']!r} is not a valid {r['answer_type']}")
        elif normalize_answer(extract_answer(r["solution"]), r["answer_type"]) != want:
            problems.append(f"line {n}: the solution does not end with the right answer")
    return problems


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rows = read_jsonl(sys.argv[1])
    problems = find_problems(rows, read_jsonl(os.path.join(ROOT, "data", "mock", "mock_test.jsonl")))
    for fam, n in sorted(Counter(r.get("family") for r in rows).items(), key=str):
        print(f"  {fam}: {n}")
    for p in problems[:20]:
        print("  -", p)
    print(f"{'PROBLEMS: ' + str(len(problems)) if problems else 'OK'} in {len(rows)} rows")
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
