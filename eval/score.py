"""Score one run on our mock test with the official scorer, and log it.

  python eval/score.py out/ --name "untouched Qwen3-1.7B"

Adds a row to report/results.csv (or --report) and writes the wrong answers to <out>/wrong.jsonl for error analysis.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "eval"), os.path.join(ROOT, "kit")]

from build_mock_test import read_jsonl, write_jsonl  # noqa: E402
from evaluate import load_predictions, normalize_answer, score  # noqa: E402

COLUMNS = ["run", "seen", "harder", "unseen", "objective", "tokens_per_puzzle"]


def score_run(out_dir, labels):
    preds = load_predictions(os.path.join(out_dir, "predictions.csv"))
    objective, splits, _ = score(preds, labels)
    texts, tokens = {}, 0
    for g in read_jsonl(os.path.join(out_dir, "generations.jsonl")):
        tokens += g["n_tokens"]
        texts.setdefault(g["id"], []).append(g["text"])
    row = {s: round(splits[s], 4) if s in splits else "" for s in ("seen", "harder", "unseen")}
    row.update(objective=round(objective, 4), tokens_per_puzzle=round(tokens / len(labels), 1))
    wrong = [{**r, "given": preds.get(r["id"], ""), "outputs": texts.get(r["id"], [])} for r in labels
             if normalize_answer(preds.get(r["id"], ""), r["answer_type"]) != normalize_answer(r["answer"], r["answer_type"])]
    return row, wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--name", required=True, help="what changed in this run")
    ap.add_argument("--labels", default=os.path.join(ROOT, "data", "mock", "mock_test.jsonl"))
    ap.add_argument("--report", default=os.path.join(ROOT, "report", "results.csv"), help="CSV report to append to")
    args = ap.parse_args()
    labels = read_jsonl(args.labels)
    row, wrong = score_run(args.out_dir, labels)
    write_jsonl(os.path.join(args.out_dir, "wrong.jsonl"), wrong)
    log = args.report
    os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    new = not os.path.exists(log)
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        if new:
            w.writeheader()
        w.writerow({"run": args.name, **row})
    for k, v in row.items():
        print(f"{k:18s} {v}")
    by_family = {}
    for r in labels:
        by_family.setdefault((r["split"], r["family"]), [0, 0])[1] += 1
    for r in wrong:
        by_family[(r["split"], r["family"])][0] += 1
    print("\nwrong answers by puzzle type")
    for (split, fam), (bad, total) in sorted(by_family.items(), key=lambda kv: -kv[1][0] / kv[1][1]):
        print(f"  {split:7s} {fam:12s} {bad}/{total}")


if __name__ == "__main__":
    main()
