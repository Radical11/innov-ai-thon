"""Harder versions of the 8 official types, each re-solved from the question text by separate code."""
import helpers  # noqa: F401  (sets the import path)
import datetime
import random
import re
import unittest
from itertools import permutations

import harder_puzzles as hp
from evaluate import ANSWER_FORMAT_HINT, normalize_answer

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
COMPASS = ["North", "North-East", "East", "South-East", "South", "South-West", "West", "North-West"]


def many(family, n=16, seed=21):
    rng = random.Random(seed)
    return [hp.FAMILIES[family](rng) for _ in range(n)]


def names_in(text):
    return re.split(r", | and ", text)


class Resolve(unittest.TestCase):
    def check(self, family, solve, n=16):
        for p in many(family, n):
            self.assertEqual((p["family"], p["difficulty"]), (family, 4))
            self.assertTrue(p["question"].endswith(ANSWER_FORMAT_HINT[p["answer_type"]]))
            self.assertNotEqual(normalize_answer(p["answer"], p["answer_type"]), "")
            self.assertEqual(str(solve(p["question"])), p["answer"], p["question"])

    def test_the_eight_official_types(self):
        self.assertEqual(sorted(hp.FAMILIES), ["arith", "blood", "calendar", "coding", "direction", "scheduling", "seating", "series"])
        rows = hp.make(16, seed=1)
        self.assertEqual((rows, len({r["question"] for r in rows})), (hp.make(16, seed=1), 16))

    def test_arith(self):
        def solve(q):
            if "innings" in q:
                avg, n, first, second, goal = map(int, re.search(r"average of (\d+) after (\d+) innings.*scores (\d+) and (\d+) in the next two.*exactly (\d+)", q).groups())
                return goal * (n + 3) - avg * n - first - second
            people = names_in(re.match(r"Friends (.+?) shared", q)[1])
            money = dict.fromkeys(people, 0)
            for payer, amount, who in re.findall(r"(\w+) paid ₹([\d,]+) for .+?, to be split equally among (.+?)\.", q):
                share = people if who == "all of them" else names_in(who)
                money[payer] += int(amount.replace(",", ""))
                self.assertEqual(int(amount.replace(",", "")) % len(share), 0)
                for x in share:
                    money[x] -= int(amount.replace(",", "")) // len(share)
            return money[re.search(r"what is (\w+)'s net balance", q)[1]]
        self.check("arith", solve, 40)

    def test_blood(self):
        """Give everyone a set of facts, merge people who must be the same, and read the relation off by gendered steps."""
        steps = {"father": "u", "mother": "u", "son": "d", "daughter": "d", "brother": "s", "sister": "s", "husband": "m", "wife": "m"}
        male = {"father", "son", "brother", "husband", "grandfather", "grandson", "uncle", "nephew", "father-in-law", "son-in-law", "brother-in-law"}
        meaning = {"u": ("father", "mother"), "d": ("son", "daughter"), "s": ("brother", "sister"), "m": ("husband", "wife"), "uu": ("grandfather", "grandmother"),
                   "dd": ("grandson", "granddaughter"), "su": ("uncle", "aunt"), "msu": ("uncle", "aunt"), "ds": ("nephew", "niece"), "dsm": ("nephew", "niece"),
                   "dsu": ("cousin", "cousin"), "um": ("father-in-law", "mother-in-law"), "md": ("son-in-law", "daughter-in-law"),
                   "sm": ("brother-in-law", "sister-in-law"), "ms": ("brother-in-law", "sister-in-law")}

        def simplify(path):  # letters read left to right: X is the <1st> of the <2nd> of ... Y
            rules = {"us": "u", "ss": "s", "sd": "d", "mu": "u", "dm": "d", "ud": "m", "du": "s"}
            while hit := next((k for k in rules if k in path), None):
                path = path.replace(hit, rules[hit], 1)
            return path

        def solve(q):
            facts = {a: (rel, b) for a, rel, b in re.findall(r"(\w+) is the (\w+) of (\w+)\.", q)}
            x, y = re.search(r'sentence "(\w+) is (\w+)\'s ____', q).groups()
            path, at = "", x
            while at != y:
                rel, at = facts[at]
                path += steps[rel]
            return meaning[simplify(path)][facts[x][0] not in male]
        self.check("blood", solve, 60)

    def test_calendar(self):
        def solve(q):
            if "wall clock" in q:
                sign, step = re.search(r"(gains|loses) (\d+) minutes every hour", q).groups()
                (h1, m1), (h2, m2) = [map(int, t) for t in re.findall(r"(\d\d):(\d\d)", q)[:2]]
                start, end = h1 * 60 + m1, h2 * 60 + m2 + 1440 * (2 if "two days later" in q else 1)
                shown = start + (end - start) * (60 + int(step) * (1 if sign == "gains" else -1)) / 60
                self.assertEqual(shown, int(shown))
                return f"{int(shown) // 60 % 24:02d}:{int(shown) % 60:02d}"
            when = [datetime.datetime.strptime(d, "%d %B %Y") for d in re.findall(r"\d+ [A-Z][a-z]+ \d{4}", q)]
            day = re.search("|".join(DAYS), q)[0]
            self.assertEqual(DAYS[when[0].weekday()], day)
            return DAYS[when[1].weekday()]
        self.check("calendar", solve, 40)

    def test_coding(self):
        def solve(q):
            pairs = re.findall(r"([A-Z]{4,}) is written as ([A-Z]{4,})", q)
            ask = re.search(r"How is ([A-Z]+) written", q)[1]
            num = lambda w: [ord(c) - 65 for c in w]  # noqa: E731
            orders = {"same": lambda w: w, "back": lambda w: w[::-1], "halves": lambda w: w[len(w) // 2:] + w[:len(w) // 2],
                      "pairs": lambda w: "".join(w[i + 1] + w[i] for i in range(0, len(w), 2))}
            found = set()
            for f in orders.values():
                moves = [[(b - a) % 26 for a, b in zip(num(f(w)), num(c))] for w, c in pairs]
                a, b = moves[0][:2]
                for rule in (lambda i: a if i % 2 == 0 else b, lambda i: a + (b - a) * i):
                    if all(m == [rule(i) % 26 for i in range(len(m))] for m in moves):
                        found.add("".join(chr((x + rule(i)) % 26 + 65) for i, x in enumerate(num(f(ask)))))
            self.assertEqual(len(found), 1)
            return found.pop()
        self.check("coding", solve, 40)

    def test_direction(self):
        def walk(text):
            at, face = 0j, {"North": 1j, "South": -1j, "East": 1, "West": -1}[re.search(r"towards the (\w+)", text)[1]]
            for turn, km in re.findall(r"(?:turns (left|right|around) and )?walks (\d+) km", text):
                face *= {"": 1, "left": 1j, "right": -1j, "around": -1}[turn]
                at += face * int(km)
            return at

        def solve(q):
            parts = q.split(" Meanwhile, ")
            gap = walk(parts[0]) if len(parts) == 1 else walk(parts[1]) - walk(parts[0])
            if "straight-line distance" in q:
                self.assertEqual(abs(gap) % 1, 0)
                return int(abs(gap))
            sign = lambda v: (v > 0) - (v < 0)  # noqa: E731
            return {(0, 1): "North", (1, 1): "North-East", (1, 0): "East", (1, -1): "South-East", (0, -1): "South", (-1, -1): "South-West",
                    (-1, 0): "West", (-1, 1): "North-West"}[sign(gap.real), sign(gap.imag)]
        self.check("direction", solve, 40)

    def test_seating(self):
        def solve(q):
            people = names_in(re.search(r"^Eight \w+, (.+?), (?:sit|are)", q)[1])
            clues, ring = re.findall(r"^\d+\. (.+)\.$", q, re.M), "circular" in q
            order = {"": 1, "immediately": 1, "second": 2, "third": 3}
            ok = []
            for rest in permutations(people[1:] if ring else people):
                line = (people[0], *rest) if ring else rest  # ring: clockwise, so the next seat is on the left; row: from the left end
                at = {x: i for i, x in enumerate(line)}
                for c in clues:
                    if m := re.fullmatch(r"(\w+) sits (immediately|second|third) to the (left|right) of (\w+)", c):
                        k = order[m[2]] * (1 if (m[3] == "left") == ring else -1)
                        good = (at[m[1]] - at[m[4]] - k) % 8 == 0 if ring else at[m[1]] == at[m[4]] + k
                    elif m := re.fullmatch(r"(\w+) sits directly opposite (\w+)", c):
                        good = (at[m[1]] - at[m[2]]) % 8 == 4
                    elif m := re.fullmatch(r"(\w+) and (\w+) are not neighbours", c):
                        gap = abs(at[m[1]] - at[m[2]])
                        good = gap != 1 and not (ring and gap == 7)
                    elif m := re.fullmatch(r"Exactly (\w+) people sit between (\w+) and (\w+)", c):
                        good = abs(at[m[2]] - at[m[3]]) - 1 == {"two": 2, "three": 3, "four": 4}[m[1]]
                    else:
                        m = re.fullmatch(r"(\w+) sits at one of the two ends of the row", c)
                        good = at[m[1]] in (0, 7)
                    if not good:
                        break
                else:
                    ok.append(line)
            self.assertEqual(len(ok), 1)
            m = re.search(r"Who sits (immediately|second|third) to the (left|right) of (\w+)\?", q)
            self.asked.append((m[3], clues))
            k = order[m[1]] * (1 if (m[2] == "left") == ring else -1)
            i = ok[0].index(m[3]) + k
            self.assertTrue(ring or 0 <= i < 8)
            return ok[0][i % 8]
        self.asked = []
        self.check("seating", solve, 25)
        for (who, clues), p in zip(self.asked, many("seating", 25)):  # no single clue may give the answer away
            self.assertFalse([c for c in clues if who in c and p["answer"] in c])

    def test_scheduling(self):
        def solve(q):
            people = names_in(re.search(r"^Six \w+, (.+?), each", q)[1])
            cities = names_in(re.search(r"a different city: (.+?)\.", q)[1])
            clues = re.findall(r"^\d+\. (.+)\.$", q, re.M)
            day = {d: i for i, d in enumerate(DAYS)}
            def read(c):
                spot = lambda t: t[:-2] if t.endswith("'s") else t  # noqa: E731
                who = r"(?:the )?([A-Z]\w+(?:'s)?) trip"
                for pattern, test in ((rf"{who} is on the day immediately before {who}", lambda a, b: b - a == 1),
                                      (rf"{who} is on an earlier day than {who}", lambda a, b: a < b),
                                      (rf"There are exactly two days between {who} and {who}", lambda a, b: abs(a - b) == 3)):
                    if m := re.fullmatch(pattern, c, re.I):
                        return [spot(m[1]), spot(m[2])], test
                if m := re.fullmatch(rf"{who} is (not )?on (\w+)", c, re.I):
                    return [spot(m[1])], lambda a: (a == day[m[3]]) != bool(m[2])
                m = re.fullmatch(r"(\w+) (goes|does not go) to (\w+)", c)
                return [m[1], m[3]], lambda a, b: (a == b) == (m[2] == "goes")
            rules, found = [read(c) for c in clues], []

            def place(todo, at):  # give out days one at a time, checking each clue as soon as it can be checked
                if not todo:
                    found.append(at)
                    return
                x, group = todo[0], people if todo[0] in people else cities
                for d in set(range(6)) - {at[y] for y in group if y in at}:
                    new = {**at, x: d}
                    if all(test(*(new[t] for t in terms)) for terms, test in rules if x in terms and all(t in new for t in terms)):
                        place(todo[1:], new)
            place(sorted(people + cities, key=lambda x: -sum(x in t for t, _ in rules)), {})
            self.assertEqual(len(found), 1)
            if m := re.search(r"Who travels on (\w+)\?", q):
                return next(x for x in people if found[0][x] == day[m[1]])
            if m := re.search(r"On which day is (\w+)'s trip\?", q):
                return DAYS[found[0][m[1]]]
            who = re.search(r"Which city does (\w+) visit\?", q)[1]
            return next(c for c in cities if found[0][c] == found[0][who])
        self.check("scheduling", solve, 24)

    def test_series(self):
        def next_value(v):
            d = [b - a for a, b in zip(v, v[1:])]
            if len(set(d)) == 1:
                return v[-1] + d[0]
            dd = [b - a for a, b in zip(d, d[1:])]
            if len(dd) > 1 and len(set(dd)) == 1:
                return v[-1] + d[-1] + dd[0]
            if len(v) > 2 and all(b == a * v[1] // v[0] for a, b in zip(v, v[1:])):
                return v[-1] * v[1] // v[0]
            return None

        def solve(q):
            terms = re.search(r": (.+?), \?", q)[1].split(", ")
            if terms[0][0].isalpha():
                letters, numbers = [ord(t[0]) - 64 for t in terms], [int(t[1:]) for t in terms]
                for i in range(1, len(letters)):  # undo the wrap-around
                    while letters[i] < letters[i - 1]:
                        letters[i] += 26
                parts = [next(x for k in (1, 2) if (x := next_value(v[len(v) % k::k])) is not None) for v in (letters, numbers)]
                return f"{chr((parts[0] - 1) % 26 + 65)}{parts[1]}"
            v = list(map(int, terms))
            self.assertIsNone(next_value(v))  # not a plain single series
            found = {x for k in (2, 3) if all(len(v[i::k]) > 2 for i in range(k)) and all(next_value(v[i::k]) is not None for i in range(k))
                     for x in [next_value(v[len(v) % k::k])]}
            self.assertEqual(len(found), 1, q)
            return found.pop()
        self.check("series", solve, 40)


if __name__ == "__main__":
    unittest.main()
