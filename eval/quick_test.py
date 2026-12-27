"""Score a model on the mock test with the same number of tries for every puzzle, so two models can be compared fairly.

  python eval/quick_test.py --weights-dir weights/ --output-dir out/ --tries 8     # needs a GPU
  python eval/quick_test.py --output-dir out/ --tries 4                            # only re-score saved answers

"one try" is the average over all tries, which is less noisy than any single one; "vote" takes the most common answer.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("eval", "kit", "")]

import solve  # noqa: E402
from build_mock_test import read_jsonl  # noqa: E402
from evaluate import normalize_answer, objective_from_splits  # noqa: E402

LABELS = os.path.join(ROOT, "data", "mock", "mock_test.jsonl")


def summary(gens, tries, labels=None):
    by_id, out = {}, {}
    for g in gens:
        by_id.setdefault(g["id"], []).append(g)
    marks = {}  # (split, family) -> [(share of tries right, vote right)]
    used = []
    labels = labels or read_jsonl(LABELS)
    asked = {r["split"] for r in labels if r["id"] in by_id}  # leave out sections this run never tried
    for r in [r for r in labels if r["split"] in asked]:
        mine = by_id.get(r["id"], [])[:tries]
        used += mine
        answers = [solve.extract_answer(g["text"]) for g in mine]
        right = lambda a: normalize_answer(a, r["answer_type"]) == normalize_answer(r["answer"], r["answer_type"])  # noqa: E731
        marks.setdefault((r["split"], r["family"]), []).append((sum(map(right, answers)) / max(1, len(answers)), right(solve.pick_answer(answers))))
    for i, name in enumerate(("one try", "vote")):
        family = {k: sum(m[i] for m in v) / len(v) for k, v in marks.items()}
        split = {s: [x for (t, _), x in family.items() if t == s] for s in {s for s, _ in marks}}
        split = {s: sum(v) / len(v) for s, v in split.items()}
        out[name] = {**split, "objective": objective_from_splits(split), "by type": family}
    out["tokens per try"] = sum(g["n_tokens"] for g in used) / max(1, len(used))
    out["no answer"] = sum(not solve.extract_answer(g["text"]) for g in used) / max(1, len(used))
    return out


def show(name, s):
    for kind in ("one try", "vote"):
        print(f"{name:28s} {kind:8s} " + "  ".join(f"{k} {s[kind][k]:.3f}" for k in ("seen", "harder", "unseen", "objective") if k in s[kind]))
    print(f"{'':28s} {s['tokens per try']:.0f} tokens per try, {s['no answer']:.0%} give no answer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--tries", type=int, default=8)
    ap.add_argument("--splits", nargs="+", default=["seen", "harder", "unseen"])
    ap.add_argument("--limit", type=int, default=600, help="only the first N puzzles (to check that everything runs)")
    args = ap.parse_args()
    rows = [r for r in read_jsonl(LABELS) if r["split"] in args.splits][:args.limit]
    if args.weights_dir:
        gens, answers = {}, {}
        model, began = solve.VllmSampler(args.weights_dir), time.time()
        for r, replies in zip(rows, model.sample([r["question"] for r in rows], args.tries, solve.SEED)):
            gens[r["id"]] = replies
            answers[r["id"]] = solve.pick_answer([solve.extract_answer(t) for t, _ in replies])
        solve.write_answers(args.output_dir, rows, answers, gens)
        print(f"{len(rows)} puzzles x {args.tries} tries in {time.time() - began:.0f}s", flush=True)
    s = summary(read_jsonl(os.path.join(args.output_dir, "generations.jsonl")), args.tries, rows)
    show(os.path.basename(os.path.normpath(args.output_dir)), s)
    print("one try, by type: " + ", ".join(f"{f} {x:.0%}" for (_, f), x in sorted(s["one try"]["by type"].items())))


if __name__ == "__main__":
    main()
