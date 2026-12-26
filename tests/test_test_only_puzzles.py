"""Every puzzle is re-solved from its text alone, by a different method from the generator's."""
import helpers  # noqa: F401  (sets the import path)
import itertools
import random
import re
import unittest

import test_only_puzzles as tp
from evaluate import ANSWER_FORMAT_HINT, normalize_answer


def many(make, n, seed=5):
    rng = random.Random(seed)
    return [make(rng, 1 + i % 3) for i in range(n)]


class CommonFormat(unittest.TestCase):
    def test_every_family_has_official_answer_types_and_format_hint(self):
        for family, make in tp.FAMILIES.items():
            for p in many(make, 30):
                self.assertEqual(p["family"], family)
                self.assertTrue(p["question"].endswith(ANSWER_FORMAT_HINT[p["answer_type"]]), p["question"])
                self.assertNotEqual(normalize_answer(p["answer"], p["answer_type"]), "")

    def test_same_seed_gives_same_puzzles(self):
        for make in tp.FAMILIES.values():
            self.assertEqual(many(make, 6), many(make, 6))


# ---- arrangement machine ----
def replay(items, order, mode):
    """order = list of (item, side), side 0 = left end, 1 = right end; the ends move inwards."""
    line, lines, left, right = list(items), [], 0, len(items) - 1
    for item, side in order:
        target = right if side else left
        if side:
            right -= 1
        else:
            left += 1
        at = line.index(item)
        if at == target:
            continue
        if mode == "swap":
            line[at], line[target] = line[target], line[at]
        else:
            line.pop(at)
            line.insert(target, item)
        lines.append(list(line))
    return lines


def orders(items):
    up = sorted(items)
    for seq in (up, up[::-1]):
        yield [(x, 0) for x in seq]
        yield [(x, 1) for x in seq]
        inner = []
        lo, hi = 0, len(seq) - 1
        while lo <= hi:
            inner.append((seq[lo], 0))
            if lo < hi:
                inner.append((seq[hi], 1))
            lo, hi = lo + 1, hi - 1
        yield inner
        yield [(x, 1 - s) for x, s in inner]


def solve_machine(q):
    conv = lambda s: [int(x) if x.isdigit() else x for x in s.split()]  # noqa: E731
    first, second = [conv(m) for m in re.findall(r"^Input: (.+)$", q, re.M)]
    shown = [conv(m) for m in re.findall(r"^Step \d+: (.+)$", q, re.M)]
    answers = set()
    for i, order in enumerate(orders(first)):
        for mode in ("shift", "swap"):
            if replay(first, order, mode) != shown:
                continue
            lines = replay(second, list(orders(second))[i], mode)
            m = re.search(r"position (\d+) from the left after step (\d+)", q)
            answers.add(str(lines[int(m[2]) - 1][int(m[1]) - 1]) if m else str(len(lines)))
    return answers


class Machine(unittest.TestCase):
    def test_example_pins_down_exactly_one_answer(self):
        for p in many(tp.machine, 150):
            self.assertEqual(solve_machine(p["question"]), {p["answer"]}, p["question"])


# ---- cubes and dice ----
AXES = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def det(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]))


def solve_views(q):
    labels = re.search(r"marked ([\w, ]+?) and (\w+)[,.]", q)
    labels = labels[1].split(", ") + [labels[2]]
    views = re.findall(r"(\w+) on top, (\w+) at the front and (\w+) on the right", q)
    ask = re.search(r"opposite (?:the face marked )?(\w+)\?", q)[1]
    out = set()
    for places in itertools.permutations(AXES):
        at = dict(zip(labels, places))
        # top = +z, front = -y, right = +x: this fixes the handedness of every view
        if all(det(at[t], at[f], at[r]) == det((0, 0, 1), (0, -1, 0), (1, 0, 0)) for t, f, r in views):
            opposite = tuple(-v for v in at[ask])
            out.add(next(k for k, v in at.items() if v == opposite))
    return out


def solve_roll(q):
    top, north, east = map(int, re.search(r"(\d) on top, (\d) facing north and (\d) facing east", q).groups())
    v = {(0, 0, 1): top, (0, 1, 0): north, (1, 0, 0): east}
    v.update({tuple(-c for c in k): 7 - n for k, n in list(v.items())})
    turn = {"north": lambda x, y, z: (x, z, -y), "south": lambda x, y, z: (x, -z, y),
            "east": lambda x, y, z: (z, y, -x), "west": lambda x, y, z: (-z, y, x)}
    for move in re.search(r"rolled ([a-z, ]+?)\.", q)[1].replace(" and then ", ", ").split(", "):
        v = {turn[move](*k): n for k, n in v.items()}
    return {v[(0, 0, 1)]}


def solve_paint(q):
    a, b, c = map(int, re.search(r"(\d+) cm long, (\d+) cm wide and (\d+) cm high", q).groups())
    k = int(re.search(r"exactly (\d)", q)[1])
    bare = re.search(r"except (?:its )?([a-z ]+?) (?:face|faces)", q)
    bare = bare[1] if bare else ""
    count = 0
    for x, y, z in itertools.product(range(a), range(b), range(c)):
        faces = (x == 0) + (x == a - 1) + (y == 0) + (y == b - 1)
        faces += (z == 0 and "bottom" not in bare) + (z == c - 1 and "top" not in bare)
        count += faces == k
    return {count}


class CubesAndDice(unittest.TestCase):
    def test_answers_match_independent_solvers(self):
        kinds = set()
        for p in many(tp.cubes, 150):
            q = p["question"]
            kind = "roll" if "rolled" in q else "paint" if "paint" in q else "views"
            kinds.add(kind)
            got = {"roll": solve_roll, "paint": solve_paint, "views": solve_views}[kind](q)
            self.assertEqual({str(x) for x in got}, {p["answer"]}, q)
        self.assertEqual(kinds, {"roll", "paint", "views"})


# ---- letter arithmetic ----
def solve_letters(q):
    a, op, b, c = re.search(r"^([A-Z]+) ([+\u00d7-]) ([A-Z]+) = ([A-Z]+)$", q, re.M).groups()
    ask = re.search(r"(?:number|digit) (?:does|is) (?:the word |the letter )?([A-Z]+)", q)[1]
    letters = sorted(set(a + b + c))
    out = set()
    for digits in itertools.permutations(range(10), len(letters)):
        val = dict(zip(letters, digits))
        if any(val[w[0]] == 0 for w in (a, b, c) if len(w) > 1):
            continue
        x, y, z = (int("".join(str(val[ch]) for ch in w)) for w in (a, b, c))
        if {"+": x + y, "-": x - y, "\u00d7": x * y}[op] == z:
            out.add(str(int("".join(str(val[ch]) for ch in ask))))
    return out


class LetterArithmetic(unittest.TestCase):
    def test_exactly_one_answer_by_trying_every_digit_assignment(self):
        for p in many(tp.letters, 24):
            self.assertEqual(solve_letters(p["question"]), {p["answer"]}, p["question"])


if __name__ == "__main__":
    unittest.main()
