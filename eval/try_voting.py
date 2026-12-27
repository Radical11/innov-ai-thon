"""Compare voting rules on saved answers, without a GPU.

  python eval/try_voting.py logs/mock600_untouched_qwen3-1.7b.generations.jsonl.gz

Each rule sees a puzzle's saved tries in a random order and decides when to stop and which answer to give. Scores are averages over
many orders. "vs plain" is the difference from a plain vote with the same most tries, with a 95% range from resampling the puzzles.
"""
import argparse
import gzip
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "kit"), ROOT]
import solve  # noqa: E402
from evaluate import normalize_answer, objective_from_splits  # noqa: E402

NUMBER = re.compile(r"-?[\d,]+(\.\d+)?")


def fits(question, key):
    """False if the question asks for a whole number and the answer isn't a number."""
    return "just the integer" not in question or bool(NUMBER.fullmatch(key))


def pick(row, tries, weight):
    votes = defaultdict(float)
    for t in tries:
        if t["key"]:
            votes[t["key"]] += weight(row, t)
    return max(votes, key=votes.get) if votes and max(votes.values()) > 0 else ""


def stop_at(tries, steps, agree):
    """How many tries to use: stop at a step once `agree` or more tries all match, or the leader can't be caught."""
    for k in steps:
        ranked = [n for _, n in Counter(t["key"] for t in tries[:k] if t["key"]).most_common(2)] + [0, 0]
        if ranked[0] == k >= agree or ranked[0] - ranked[1] > steps[-1] - k:
            return k
    return steps[-1]


def objective(rows, right, chosen=None):
    marks = defaultdict(list)
    for r in chosen or rows:
        marks[r["split"], r["family"]].append(right[r["id"]])
    split = defaultdict(list)
    for (s, _), v in marks.items():
        split[s].append(sum(v) / len(v))
    split = {s: sum(v) / len(v) for s, v in split.items()}
    return {**split, "objective": objective_from_splits(split)}


def run(rows, tries, steps, agree, weight, orders):
    right, tokens, used = defaultdict(float), 0, 0
    for order in range(orders):
        rng = random.Random(order)
        for r in rows:
            mine = rng.sample(tries[r["id"]], len(tries[r["id"]]))
            mine = mine[:stop_at(mine, steps, agree)]
            key = pick(r, mine, weight)
            right[r["id"]] += next((t["right"] for t in mine if t["key"] == key), False) / orders if key else 0
            tokens += sum(t["n_tokens"] for t in mine)
            used += len(mine)
    return right, tokens / orders / len(rows), used / orders / len(rows)


def resample(rows, a, b, times=1000):
    groups = defaultdict(list)
    for r in rows:
        groups[r["split"], r["family"]].append(r)
    rng, out = random.Random(0), []
    for _ in range(times):
        chosen = [r for g in groups.values() for r in rng.choices(g, k=len(g))]
        out.append(objective(rows, a, chosen)["objective"] - objective(rows, b, chosen)["objective"])
    out.sort()
    return out[int(0.025 * times)], out[int(0.975 * times)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("generations")
    ap.add_argument("--orders", type=int, default=60)
    args = ap.parse_args()
    with open(os.path.join(ROOT, "data", "mock", "mock_test.jsonl"), encoding="utf-8") as f:
        rows = {r["id"]: r for r in map(json.loads, f)}
    tries = defaultdict(list)
    with (gzip.open if args.generations.endswith(".gz") else open)(args.generations, "rt", encoding="utf-8") as f:
        for g in map(json.loads, f):
            r, answer = rows[g["id"]], solve.extract_answer(g["text"])
            key = solve.vote_key(answer)
            got = normalize_answer(answer, r["answer_type"])
            tries[g["id"]].append({"key": key, "n_tokens": g["n_tokens"], "right": bool(got) and got == normalize_answer(r["answer"], r["answer_type"])})
    rows = [r for r in rows.values() if r["id"] in tries]
    most = min(len(v) for v in tries.values())
    one = lambda r, t: 1.0  # noqa: E731
    rules = [("1 try", (1,), 9, one, None)]
    for k in [k for k in (4, 8) if k <= most]:
        two = tuple(range(2, k + 1, 2))
        rules += [(f"{k}, plain vote", (k,), 99, one, None),
                  (f"up to {k}, stop when 4 agree (solve.py's rule)", two, 4, one, k),
                  (f"up to {k}, stop when 3 agree", tuple(range(3, k + 1)), 3, one, k),
                  (f"up to {k}, stop when 2 agree", two, 2, one, k),
                  (f"{k}, only answers of the right kind", (k,), 99, lambda r, t: float(fits(r["question"], t["key"])), k),
                  (f"{k}, short answers count more", (k,), 99, lambda r, t: 1 / (200 + t["n_tokens"]), k),
                  (f"{k}, both of those", (k,), 99, lambda r, t: fits(r["question"], t["key"]) / (200 + t["n_tokens"]), k)]
    plain = {}
    print(f"{'rule':46s}   seen harder unseen  objective  tokens  tries   vs plain (95% range)")
    for name, steps, agree, weight, against in rules:
        right, tokens, used = run(rows, tries, steps, agree, weight, args.orders)
        s, note = objective(rows, right), ""
        if against is None:
            plain[steps[-1]] = right
        else:
            low, high = resample(rows, right, plain[against])
            note = f"{s['objective'] - objective(rows, plain[against])['objective']:+.3f} ({low:+.3f} to {high:+.3f})"
        print(f"{name:46s}  {s.get('seen', 0):.3f}  {s.get('harder', 0):.3f}  {s.get('unseen', 0):.3f}      {s['objective']:.3f}   {tokens:5.0f}   {used:4.1f}   {note}")


if __name__ == "__main__":
    main()
