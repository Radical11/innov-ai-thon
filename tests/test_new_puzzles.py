"""Most new puzzle types are re-solved from the question text alone, by different code from the generator's."""
import helpers  # noqa: F401  (sets the import path)
import os
import random
import re
import sys
import unittest
from itertools import permutations, product

sys.path.insert(0, os.path.join(helpers.ROOT, "train"))
import new_puzzles as np  # noqa: E402
from evaluate import ANSWER_FORMAT_HINT, normalize_answer  # noqa: E402
from test_only_puzzles import FAMILIES as TEST_ONLY  # noqa: E402

KIT = {"arith", "blood", "calendar", "coding", "direction", "scheduling", "seating", "series"}


MORE = ("taller", "older", "richer", "faster")


def many(family, n=45, seed=11):
    rng = random.Random(seed)
    return [np.FAMILIES[family](rng, 1 + i % 3) for i in range(n)]


def body(p):
    return p["question"][: -len(ANSWER_FORMAT_HINT[p["answer_type"]])].strip()


def which(first, second):
    return "both" if first and second else "I" if first else "II" if second else "none"


class Format(unittest.TestCase):
    def test_types_are_new_and_correctly_labelled(self):
        self.assertFalse(set(np.FAMILIES) & (KIT | set(TEST_ONLY)))
        for family in np.FAMILIES:
            for p in many(family, 30):
                self.assertEqual(p["family"], family)
                self.assertTrue(p["question"].endswith(ANSWER_FORMAT_HINT[p["answer_type"]]))
                self.assertNotEqual(normalize_answer(p["answer"], p["answer_type"]), "", p)

    def test_batch_is_even_unique_and_repeatable(self):
        rows = np.make(110, seed=3)
        self.assertEqual(rows, np.make(110, seed=3))
        self.assertEqual(len({r["question"] for r in rows}), 110)
        self.assertEqual({sum(r["family"] == f for r in rows) for f in np.FAMILIES}, {10})


class Resolve(unittest.TestCase):
    def check(self, family, solve):
        for p in many(family):
            self.assertEqual(str(solve(body(p))), p["answer"], p["question"])

    def test_knights(self):
        def solve(q):
            said = re.findall(r'(\w+) says: "(.+?)"', q)
            people = [s for s, _ in said]

            def true(text, liar):
                if m := re.fullmatch(r"(\w+) is a (liar|truth-teller)\.", text):
                    return liar[m[1]] == (m[2] == "liar")
                if m := re.fullmatch(r"(\w+) and (\w+) are of the same type\.", text):
                    return liar[m[1]] == liar[m[2]]
                return sum(liar.values()) == int(re.fullmatch(r"Exactly (\d) of us (?:is a liar|are liars)\.", text)[1])
            ok = [w for bits in product((0, 1), repeat=len(people)) for w in [dict(zip(people, map(bool, bits)))]
                  if all(true(t, w) != w[s] for s, t in said)]
            self.assertEqual(len(ok), 1)
            if "How many" in q:
                return sum(ok[0].values())
            return next(x for x in people if ok[0][x] == ("only liar" in q))
        self.check("knights", solve)

    def test_ranking(self):
        def solve(q):
            if m := re.search(r"(\d+)\w\w from the top and (\d+)\w\w from the bottom", q):
                return int(m[1]) + int(m[2]) - 1
            people = re.split(r", | and ", re.search(r"^(.+?) (?:compared|took)", q)[1])
            clues = re.findall(r"^\d+\. (.+)\.$", q, re.M)
            ok = []
            for order in permutations(people):
                at = {x: i for i, x in enumerate(order)}

                def true(c):
                    if m := re.fullmatch(r"Exactly (\d) (?:person is|people are) (\w+) than (\w+)", c):
                        return (at[m[3]] if m[2] in MORE else len(at) - 1 - at[m[3]]) == int(m[1])
                    if m := re.fullmatch(r"(\w+) is \w+ than (\w+) but \w+ than (\w+)", c):
                        return at[m[2]] < at[m[1]] < at[m[3]]
                    m = re.fullmatch(r"(\w+) is (\w+) than (\w+)", c)
                    return (at[m[1]] < at[m[3]]) == (m[2] in MORE)
                if all(map(true, clues)):
                    ok.append(at)
            ask = q.splitlines()[-1]
            if m := re.search(r"How many people are \w+ than (\w+)\?", ask):
                found = {w[m[1]] for w in ok}
            else:
                m = re.search(r"Who is the (second |third )?(\w+)\?", ask)
                spot = [None, "second ", "third "].index(m[1])
                spot = spot if m[2] in ("tallest", "oldest", "richest", "fastest") else len(people) - 1 - spot
                found = {next(x for x in people if w[x] == spot) for w in ok}
            self.assertEqual(len(found), 1)
            return found.pop()
        self.check("ranking", solve)

    def test_syllogism(self):
        def solve(q):
            find = lambda t: re.findall(r"(All|No|Some) (\w+) are (not )?(\w+)\.", t)  # noqa: E731
            top, rest = q.split("Conclusions:")
            premises, ends = find(top), find(rest)
            terms = sorted({t for _, a, _, b in premises for t in (a, b)})
            kinds = [frozenset(t for t, b in zip(terms, bits) if b) for bits in product((0, 1), repeat=len(terms)) if any(bits)]
            true = lambda s, w: {"All": all(s[3] in k for k in w if s[1] in k), "No": not any(s[1] in k and s[3] in k for k in w),  # noqa: E731
                                 "Some": any(s[1] in k and (s[3] in k) != bool(s[2]) for k in w)}[s[0]]
            # A conclusion fails if some world breaks it; such a world never needs more kinds of thing than this.
            allowed = [k for k in kinds if all(true(p, [k]) for p in premises if p[0] != "Some")]
            holds = []
            for c in ends:
                keep = allowed if c[0] == "Some" else None
                if keep is not None:  # leave out every kind that would make "Some..." true, then see if the rest still works
                    world = [k for k in allowed if not (c[1] in k and (c[3] in k) != bool(c[2]))]
                    holds.append(not (all(true(p, world) for p in premises) and all(any(t in k for k in world) for t in terms)))
                else:  # everything allowed at once is the world most likely to break "All" and "No"
                    holds.append(true(c, allowed))
            return which(*holds)
        self.check("syllogism", solve)

    def test_inequality(self):
        def solve(q):
            top, rest = q.split("Conclusions:")
            chains = [re.findall(r"[A-Z]|[<>=≤≥]", c) for c in re.search(r"Statements: (.+)", top)[1].split(", ")]
            pairs = [tuple(c[i:i + 3]) for c in chains for i in range(0, len(c) - 2, 2)]
            ends = [re.findall(r"[A-Z]|[<>=≤≥]", c) for c in re.findall(r"^I+\. (.+)$", rest, re.M)]
            names = sorted({x for a, _, b in pairs for x in (a, b)})
            reach = {(x, y): 0 if x == y else -1 for x in names for y in names}  # 0: x <= y is certain, 1: x < y is certain
            for a, s, b in pairs:
                for x, y, strict in {"<": [(a, b, 1)], "≤": [(a, b, 0)], ">": [(b, a, 1)], "≥": [(b, a, 0)], "=": [(a, b, 0), (b, a, 0)]}[s]:
                    reach[x, y] = max(reach[x, y], strict)
            for k, i, j in product(names, repeat=3):
                if reach[i, k] >= 0 and reach[k, j] >= 0:
                    reach[i, j] = max(reach[i, j], reach[i, k], reach[k, j])
            sure = {"<": lambda a, b: reach[a, b] == 1, ">": lambda a, b: reach[b, a] == 1, "≤": lambda a, b: reach[a, b] >= 0,
                    "≥": lambda a, b: reach[b, a] >= 0, "=": lambda a, b: reach[a, b] >= 0 and reach[b, a] >= 0}
            return which(*(sure[s](a, b) for a, s, b in ends))
        self.check("inequality", solve)

    def test_operators(self):
        def solve(q):
            if "stands for" in q:
                means = dict(re.findall(r"'(.)' stands for '(.)'", q))
                shown = re.search(r"value of (.+)\?", q)[1]
                return eval("".join(means.get(c, c) for c in shown).replace("×", "*").replace("−", "-"))
            rules = {s: r for s, r in re.findall(r"a (\S) b = ([^,.;]+)", q)}
            fix = lambda r: re.sub(r"(\d)([ab])", r"\1*\2", r).replace("×", "*").replace("−", "-")  # noqa: E731
            text = re.search(r"value of (.+)\?", q)[1]
            inner = re.compile(r"\(?(-?\d+) ([◊★]) (-?\d+)\)?")
            while m := (re.search(r"\((-?\d+) ([◊★]) (-?\d+)\)", text) or inner.search(text)):
                text = text[:m.start()] + str(eval(fix(rules[m[2]]), {"a": int(m[1]), "b": int(m[3])})) + text[m.end():]
            return int(text)
        self.check("operators", solve)

    def test_tracking(self):
        def solve(q):
            has = dict(re.findall(r"(\w+) has the (\w+)", q))
            for a, b in re.findall(r"(\w+) and (\w+) swap", q):
                has[a], has[b] = has[b], has[a]
            if m := re.search(r"Who has the (\w+) at the end", q):
                return next(p for p, x in has.items() if x == m[1])
            return has[re.search(r"What does (\w+) have", q)[1]]
        self.check("tracking", solve)

    def test_conditions(self):
        def solve(q):
            people = re.split(r", | and ", re.search(r"whether (.+?) will come", q)[1])
            ok = []
            for bits in product((False, True), repeat=len(people)):
                w = dict(zip(people, bits))

                def true(c):
                    if m := re.fullmatch(r"If (\w+) comes, then (\w+) (comes|does not come)", c):
                        return not w[m[1]] or w[m[2]] == (m[3] == "comes")
                    if m := re.fullmatch(r"Exactly one of (\w+) and (\w+) comes", c):
                        return w[m[1]] != w[m[2]]
                    if m := re.fullmatch(r"At least one of (\w+) and (\w+) comes", c):
                        return w[m[1]] or w[m[2]]
                    m = re.fullmatch(r"(\w+) (comes|does not come)", c)
                    return w[m[1]] == (m[2] == "comes")
                if all(map(true, re.findall(r"^\d+\. (.+)\.$", q, re.M))):
                    ok.append(w)
            self.assertEqual(len(ok), 1)
            if "How many" in q:
                return sum(ok[0].values())
            return next(x for x in people if ok[0][x] == ("only person who comes" in q))
        self.check("conditions", solve)

    def test_counting(self):
        def solve(q):
            lo, hi = map(int, re.search(r"from (\d+) to (\d+)", q).groups())
            rule = re.search(r"\(both included\) (.+)\?", q)[1]
            tests = {r"are divisible by (\d+) but not by (\d+)": lambda n, x, y: not n % x and n % y > 0,
                     r"are divisible by both (\d+) and (\d+)": lambda n, x, y: not n % x and not n % y,
                     r"are divisible by (\d+) or (\d+) \(or both\)": lambda n, x, y: not n % x or not n % y,
                     r"have digits that add up to (\d+)": lambda n, x: sum(map(int, str(n))) == x,
                     r"contain the digit (\d) at least once": lambda n, x: str(x) in str(n)}
            m, test = next((m, t) for r, t in tests.items() if (m := re.fullmatch(r, rule)))
            return sum(bool(test(n, *map(int, m.groups()))) for n in range(lo, hi + 1))
        self.check("counting", solve)

    def test_ages(self):
        def solve(q):
            people = re.split(r", | and ", re.search(r"ages of (.+?) are whole", q)[1])
            clues = re.findall(r"^\d+\. (.+)\.$", q, re.M)

            def true(c, w):
                if m := re.fullmatch(r"(\w+) is (\d+) years? older than (\w+)", c):
                    return w[m[1]] == w[m[3]] + int(m[2])
                if m := re.fullmatch(r"In (\d+) years?, (\w+) will be (\d+) times as old as (\w+)", c):
                    return w[m[2]] + int(m[1]) == int(m[3]) * (w[m[4]] + int(m[1]))
                if m := re.fullmatch(r"(\w+) is (\d+) times as old as (\w+)", c):
                    return w[m[1]] == int(m[2]) * w[m[3]]
                m = re.fullmatch(r"Their ages add up to (\d+)", c)
                return sum(w.values()) == int(m[1])
            ok, need = [], [c for c in clues if "Their" not in c]
            for a, b in product(range(1, 100), repeat=2):
                w = {people[0]: a, people[1]: b}
                if len(people) == 2:
                    ok += [w] * all(true(c, w) for c in clues)
                elif all(true(c, w) for c in need if people[2] not in c):
                    ok += [v for x in range(1, 100) for v in [{**w, people[2]: x}] if all(true(c, v) for c in clues)]
            who = re.search(r"How old is (\w+) now", q)[1]
            self.assertEqual(len({w[who] for w in ok}), 1)
            return ok[0][who]
        self.check("ages", solve)

    def test_table(self):
        def solve(q):
            head, *rows = [[c.strip() for c in line.split("|")] for line in q.splitlines() if "|" in line]
            data = {r[0]: dict(zip(head[1:], map(int, r[1:]))) for r in rows}
            ask = q.splitlines()[-1]
            if "highest total" in ask or "lowest total" in ask:
                order = sorted(data, key=lambda x: sum(data[x].values()))
                return order[-1] if "highest" in ask else order[0]
            if m := re.search(r"more than (\d+) in (\w+) and more than (\d+) in (\w+)", ask):
                return sum(d[m[2]] > int(m[1]) and d[m[4]] > int(m[3]) for d in data.values())
            m = re.search(r"difference between (\w+)'s total and (\w+)'s total", ask)
            return abs(sum(data[m[1]].values()) - sum(data[m[2]].values()))
        self.check("table", solve)

    def test_sets(self):
        def solve(q):
            total = int(re.search(r"(?:of|group of) (\d+)", q)[1])
            nums = {tuple(sorted(re.split(r", | and ", m[1]))): int(m[0]) for m in re.findall(r"(\d+) like ((?:[a-z]+, )?[a-z]+ and [a-z]+|[a-z]+)", q)}
            none = re.search(r"(\d+) like none", q)
            singles = [k for k in nums if len(k) == 1 and k != ("none",)]
            if len(singles) == 2:
                a, b = (nums[k] for k in singles)
                if none:
                    return a + b + int(none[1]) - total
                return total - (a + b - nums[tuple(sorted(x[0] for x in singles))])
            three = sum(v for k, v in nums.items() if len(k) == 1) - sum(v for k, v in nums.items() if len(k) == 2)
            return total - three - next(v for k, v in nums.items() if len(k) == 3)
        self.check("sets", solve)


if __name__ == "__main__":
    unittest.main()
