"""Build our mock hidden test: 200 seen + 200 harder + 200 unseen puzzles.

  python eval/build_mock_test.py                                  # before the Data role has harder puzzles
  python eval/build_mock_test.py --harder data/mock/harder.jsonl  # with them; seen and unseen stay the same

Writes data/mock/mock_test.jsonl (with answers, for scoring) and data/mock/mock_inputs.jsonl (what the model sees).
"""
from __future__ import annotations

import argparse
import json
import os
import random

from test_only_puzzles import FAMILIES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED, PER_SPLIT = 2027, 200
KEEP = ("family", "difficulty", "answer_type", "question", "answer")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def pick_evenly(rows, total, rng):
    """The same number from every family."""
    families = sorted({r["family"] for r in rows})
    out = []
    for i, fam in enumerate(families):
        pool = [r for r in rows if r["family"] == fam]
        want = total // len(families) + (i < total % len(families))
        if len(pool) < want:
            raise SystemExit(f"need {want} '{fam}' puzzles, found {len(pool)}")
        out += rng.sample(pool, want)
    return out


def make_unseen(total, rng):
    out, used, names = [], set(), sorted(FAMILIES)
    while len(out) < total:
        p = FAMILIES[names[len(out) % len(names)]](rng, 1 + len(out) // len(names) % 3)
        if p["question"] not in used:
            used.add(p["question"])
            out.append(p)
    return out


def build(dev, harder):
    splits = {"seen": pick_evenly(dev, PER_SPLIT, random.Random(f"{SEED}-seen")),
              "unseen": make_unseen(PER_SPLIT, random.Random(f"{SEED}-unseen"))}
    if harder:
        splits["harder"] = pick_evenly(harder, PER_SPLIT, random.Random(f"{SEED}-harder"))
    rows = []
    for code, split in (("a", "seen"), ("b", "unseen"), ("c", "harder")):  # coded ids, so they give nothing away
        for i, r in enumerate(splits.get(split, [])):
            rows.append({"id": f"{code}{i:03d}", "split": split, **{k: r[k] for k in KEEP}})
    random.Random(SEED).shuffle(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default=os.path.join(ROOT, "data", "kit", "dev.jsonl"))
    ap.add_argument("--harder")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "mock"))
    args = ap.parse_args()
    rows = build(read_jsonl(args.dev), read_jsonl(args.harder) if args.harder else [])
    os.makedirs(args.out, exist_ok=True)
    write_jsonl(os.path.join(args.out, "mock_test.jsonl"), rows)
    write_jsonl(os.path.join(args.out, "mock_inputs.jsonl"), [{"id": r["id"], "question": r["question"]} for r in rows])
    counts = {s: sum(r["split"] == s for r in rows) for s in ("seen", "harder", "unseen")}
    print(f"wrote {len(rows)} puzzles to {args.out}: {counts}")
    if not args.harder:
        print("no harder puzzles yet: the objective covers seen and unseen only")


if __name__ == "__main__":
    main()
