"""Harder versions of the 8 official puzzle types, for our mock test only. Nobody trains on these.

  python eval/harder_puzzles.py 200 data/mock/harder.jsonl

The hidden test has a "harder" part, but the organisers don't say how it differs. Ours go one step past difficulty 3: more
people, more steps, longer chains. Answers come from trying every arrangement or following the steps exactly.
"""
from __future__ import annotations

import datetime
import json
import os
import random
import sys
from itertools import permutations, product

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "train"), os.path.join(ROOT, "kit")]
from new_puzzles import NAMES, fewest_clues, listed, numbered, puzzle  # noqa: E402

LEVEL = 4
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------- arithmetic: long bill splitting, two-step averages
BILLS = ("a houseboat", "train tickets", "a boat ride", "cab fare", "dinner", "a museum visit", "snacks", "hotel rooms", "a trekking guide")


def arith(rng):
    if rng.random() < 0.3:
        avg, n = rng.randint(25, 50), rng.randint(8, 24)
        first, second, goal = rng.randint(5, 90), rng.randint(5, 90), avg + rng.randint(1, 4)
        need = goal * (n + 3) - avg * n - first - second
        if not 0 <= need <= 200:
            return arith(rng)
        who = rng.choice(NAMES)
        return puzzle("arith", LEVEL, "integer", f"{who} has a batting average of {avg} after {n} innings (out every time). {who} then scores {first} and "
                      f"{second} in the next two innings, getting out both times. How many runs must {who} score in the innings after that (getting out) "
                      f"to make the average exactly {goal}?", need)
    people = rng.sample(NAMES, rng.choice([6, 7]))
    money, lines = dict.fromkeys(people, 0), []
    for bill in rng.sample(BILLS, 6):
        payer = rng.choice(people)
        share = people if rng.random() < 0.4 else sorted(rng.sample(people, rng.randint(3, len(people) - 1)), key=people.index)
        each = rng.randint(4, 60) * 10
        money[payer] += each * len(share)
        for p in share:
            money[p] -= each
        among = "all of them" if share is people else listed(share)
        lines.append(f"{payer} paid ₹{each * len(share):,} for {bill}, to be split equally among {among}.")
    asked = rng.choice([p for p in people if money[p]])
    return puzzle("arith", LEVEL, "integer", f"Friends {listed(people)} shared expenses on a weekend trip to Goa. {' '.join(lines)} After all bills are split as "
                  f"described, what is {asked}'s net balance in rupees? Give a positive number if {asked} should receive money and a negative number if "
                  f"{asked} should pay.", money[asked])


# ---------------------------------------------------------------- blood relations: five links, read off a real family tree
MEN = "Aarav Arjun Chirag Dhruv Farhan Harsh Imran Kabir Manav Mohan Nikhil Omkar Pranav Rahul Ravi Rohan Tarun Varun Vikram Yash Dev Suresh Gopal Ishaan".split()
WOMEN = "Aditi Ananya Bhavna Deepa Esha Gauri Isha Jaya Kavya Leela Meera Neha Nisha Pooja Priya Riya Sana Sneha Tara Uma Zoya Divya Lakshmi Swati".split()
WORDS = ("father mother son daughter brother sister grandfather grandmother grandson granddaughter uncle aunt nephew niece husband wife cousin "
         "father-in-law mother-in-law son-in-law daughter-in-law brother-in-law sister-in-law").split()


class Family:
    def __init__(self, rng):
        self.rng, self.man, self.parents, self.spouse = rng, [], [], {}
        old = self.couple(self.person(), None)
        for _ in range(3):
            child = self.person(old)
            if rng.random() < 0.8:
                partner_parents = self.couple(self.person(), None)
                partner = self.person(partner_parents, man=not self.man[child])
                self.person(partner_parents)  # the partner's brother or sister
                pair = self.couple(child, partner)
                kids = [self.person(pair) for _ in range(rng.randint(1, 3))]
                if rng.random() < 0.5:
                    self.person(self.couple(kids[0], None))

    def person(self, parents=None, man=None):
        self.man.append(self.rng.random() < 0.5 if man is None else man)
        self.parents.append(parents)
        return len(self.man) - 1

    def couple(self, a, b):
        b = self.person(man=not self.man[a]) if b is None else b
        self.spouse[a], self.spouse[b] = b, a
        return frozenset((a, b))

    def up(self, x):
        return set(self.parents[x] or ())

    def down(self, x):
        return {y for y, p in enumerate(self.parents) if p and x in p}

    def siblings(self, x):
        return {y for y, p in enumerate(self.parents) if p and p == self.parents[x] and y != x}

    def partner(self, x):
        return {self.spouse[x]} if x in self.spouse else set()

    def each(self, step, group):
        return set().union(*map(step, group)) if group else set()

    def relations(self, y):
        """{word pair: everyone who is that to y}"""
        aunts = self.each(self.siblings, self.up(y))
        near = self.siblings(y) | self.each(self.siblings, self.partner(y))
        return {("father", "mother"): self.up(y), ("son", "daughter"): self.down(y), ("brother", "sister"): self.siblings(y), ("husband", "wife"): self.partner(y),
                ("grandfather", "grandmother"): self.each(self.up, self.up(y)), ("grandson", "granddaughter"): self.each(self.down, self.down(y)),
                ("uncle", "aunt"): aunts | self.each(self.partner, aunts), ("nephew", "niece"): self.each(self.down, near), ("cousin", "cousin"): self.each(self.down, aunts),
                ("father-in-law", "mother-in-law"): self.each(self.up, self.partner(y)), ("son-in-law", "daughter-in-law"): self.each(self.partner, self.down(y)),
                ("brother-in-law", "sister-in-law"): self.each(self.siblings, self.partner(y)) | self.each(self.partner, self.siblings(y))}


def blood(rng):
    while True:
        fam = Family(rng)
        path = [rng.randrange(len(fam.man))]
        steps = []
        while len(path) < 6:
            x = path[-1]
            ways = [(w, y) for w, group in ((("father", "mother"), fam.up(x)), (("son", "daughter"), fam.down(x)), (("brother", "sister"), fam.siblings(x)),
                                            (("husband", "wife"), fam.partner(x))) for y in sorted(group) if y not in path]
            if not ways:
                break
            word, y = rng.choice(ways)
            steps.append(word[not fam.man[y]])
            path.append(y)
        if len(path) < 6:
            continue
        found = [w[not fam.man[path[-1]]] for w, group in fam.relations(path[0]).items() if path[-1] in group]
        if len(found) == 1:
            break
    men, women = rng.sample(MEN, len(MEN)), rng.sample(WOMEN, len(WOMEN))
    name = {p: (men if fam.man[p] else women).pop() for p in path}
    lines = [f"{name[b]} is the {word} of {name[a]}." for a, b, word in zip(path, path[1:], steps)]
    rng.shuffle(lines)
    x, y = name[path[-1]], name[path[0]]
    return puzzle("blood", LEVEL, "word", f"Consider these statements about the members of a joint family. {' '.join(lines)} Assume every marriage is between a man and a "
                  f"woman, nobody has married more than once, there are no step- or half-relations, and there are no family links other than those implied by the "
                  f"statements. How is {x} related to {y}? Complete the sentence \"{x} is {y}'s ____.\" Choose one word from: {', '.join(WORDS)}.", found[0])


# ---------------------------------------------------------------- calendar: dates 60 to 180 years apart, clocks running for days
def calendar(rng):
    if rng.random() < 0.4:
        while True:
            gain, late, sign = rng.choice([2, 3, 4, 5, 6, 8, 10, 12]), rng.choice([1, 2]), rng.choice([1, -1])
            start, end = rng.randrange(0, 1440, 5), rng.randrange(0, 1440, 5) + 1440 * late
            if (end - start) * gain % 60 == 0 and (end - start) % 60:
                break
        shown = (end + sign * (end - start) * gain // 60) % 1440
        clock = lambda m: f"{m // 60 % 24:02d}:{m % 60:02d}"  # noqa: E731
        return puzzle("calendar", LEVEL, "time", f"A wall clock is set to the correct time at {clock(start)}. It {'gains' if sign > 0 else 'loses'} {gain} minutes every hour (of "
                      f"correct time). What time does the clock show when the correct time is {clock(end)} {'two days later' if late == 2 else 'the next day'}?", clock(shown))
    first = datetime.date(1800, 1, 1) + datetime.timedelta(days=rng.randrange(120 * 365))
    second = first + datetime.timedelta(days=rng.randrange(60 * 365, 180 * 365))
    if rng.random() < 0.5:
        first, second = second, first
    say = lambda d: f"{d.day} {d:%B} {d.year}"  # noqa: E731
    return puzzle("calendar", LEVEL, "day", f"Given that {say(first)} is a {DAYS[first.weekday()]}, find the day of the week of {say(second)}. Use the Gregorian calendar.",
                  DAYS[second.weekday()])


# ---------------------------------------------------------------- codes: rearrange, then shift by a changing amount
CODE_WORDS = ("MOUNTAIN ELEPHANT NOTEBOOK SANDWICH HOSPITAL UMBRELLA KEYBOARD PAINTING DAUGHTER BIRTHDAY COMPUTER FOOTBALL TRIANGLE CHAMPION "
              "FESTIVAL GARDEN BASKET CARPET MARKET PENCIL TEMPLE WINDOW JUNGLE SILVER BRIDGE MONKEY PLANET").split()
ORDERS = [("same", lambda w: w), ("back", lambda w: w[::-1]), ("halves", lambda w: w[len(w) // 2:] + w[:len(w) // 2]),
          ("pairs", lambda w: "".join(w[i + 1] + w[i] for i in range(0, len(w), 2)))]


def encode(word, order, steady, a, b):
    """steady: shifts a, b, a, b...; otherwise a, a+b, a+2b..."""
    return "".join(chr((ord(c) - 65 + ((a if i % 2 == 0 else b) if steady else a + b * i)) % 26 + 65) for i, c in enumerate(order(word)))


def coding(rng):
    while True:
        shown, asked = rng.sample(CODE_WORDS, 2), rng.choice(CODE_WORDS)
        rule = (rng.choice(ORDERS[1:])[1], rng.random() < 0.5, rng.choice([-6, -5, -4, -3, 2, 3, 4, 5, 6]), rng.choice([-3, -2, 1, 2, 3]))
        if asked in shown or rule[2] == rule[3]:
            continue
        codes = [encode(w, *rule) for w in shown]
        fits = {encode(asked, f, s, a, b) for (_, f), s, a, b in product(ORDERS, (True, False), range(26), range(26))
                if encode(shown[0], f, s, a, b) == codes[0] and encode(shown[1], f, s, a, b) == codes[1]}
        if len(fits) == 1:
            break
    return puzzle("coding", LEVEL, "sequence", f"In a certain code language, every word is coded by applying the same rule to its letters. Letters are counted in alphabetical "
                  f"order with wrap-around (after Z comes A, and before A comes Z). {shown[0]} is written as {codes[0]} and {shown[1]} is written as {codes[1]}. "
                  f"How is {asked} written in that code?", fits.pop())


# ---------------------------------------------------------------- directions: ten-leg walks, or two long walks compared
FACES = ["North", "East", "South", "West"]
STEP = [(0, 1), (1, 0), (0, -1), (-1, 0)]


def walk(rng, who, legs, start):
    face, x, y, text = rng.randrange(4), 0, 0, []
    for i in range(legs):
        turn, km = rng.choice([("left", -1), ("right", 1), ("left", -1), ("right", 1), ("around", 2)]), rng.randint(2, 15)
        if i:
            face = (face + turn[1]) % 4
        x, y = x + STEP[face][0] * km, y + STEP[face][1] * km
        text.append(f"Then {who} turns {turn[0]} and walks {km} km." if i else f"{start}walks {km} km towards the {FACES[face]}.")
    return " ".join(text), x, y


def compass(x, y):
    ns, ew = "North" if y > 0 else "South" if y < 0 else "", "East" if x > 0 else "West" if x < 0 else ""
    return "-".join(filter(None, (ns, ew)))


def direction(rng):
    kind = rng.randrange(3)
    while True:
        a, b = rng.sample(NAMES, 2)
        if kind == 0:
            t1, x1, y1 = walk(rng, a, 6, f"{a} ")
            t2, x2, y2 = walk(rng, b, 6, f"{b} ")
            if (x1, y1) != (x2, y2):
                return puzzle("direction", LEVEL, "direction", f"{a} and {b} both start from the school gate. {t1} Meanwhile, {t2} At the end, in which direction is {b} from {a}?",
                              compass(x2 - x1, y2 - y1))
            continue
        text, x, y = walk(rng, a, 10, f"{a} starts from home and ")
        if kind == 1 and (x or y):
            return puzzle("direction", LEVEL, "direction", f"{text} In which direction is {a}'s final position from home?", compass(x, y))
        far = round((x * x + y * y) ** 0.5)
        if kind == 2 and x and y and far * far == x * x + y * y:
            return puzzle("direction", LEVEL, "integer", f"{text} What is the straight-line distance (in km) between {a}'s final position and home?", far)


# ---------------------------------------------------------------- seating: eight people
def seating(rng):
    ring = rng.random() < 0.5
    worlds = [(0, *p) for p in permutations(range(1, 8))] if ring else list(permutations(range(8)))  # w[i] = seat of person i
    far = {1: "immediately", 2: "second", 3: "third"}
    # Ring seats run clockwise, so the next seat is on the left. Row seats run from the left end.
    left = 1 if ring else -1
    while True:
        people, true = rng.sample(NAMES, 8), rng.choice(worlds)
        clues = []
        for a, b in permutations(range(8), 2):
            for k in far:
                for side, sign in (("left", left), ("right", -left)):
                    if ring and (true[a] - true[b] - sign * k) % 8 == 0:
                        clues.append((f"{people[a]} sits {far[k]} to the {side} of {people[b]}", lambda w, a=a, b=b, s=sign * k: (w[a] - w[b] - s) % 8 == 0))
                    elif not ring and true[a] == true[b] + sign * k:
                        clues.append((f"{people[a]} sits {far[k]} to the {side} of {people[b]}", lambda w, a=a, b=b, s=sign * k: w[a] == w[b] + s))
            gap = abs(true[a] - true[b])
            if a < b and ring and gap == 4:
                clues.append((f"{people[a]} sits directly opposite {people[b]}", lambda w, a=a, b=b: (w[a] - w[b]) % 8 == 4))
            if a < b and gap != 1 and not (ring and gap == 7) and rng.random() < 0.6:
                clues.append((f"{people[a]} and {people[b]} are not neighbours", lambda w, a=a, b=b: abs(w[a] - w[b]) != 1 and not (ring and abs(w[a] - w[b]) == 7)))
            if a < b and not ring and gap in (3, 4, 5):
                clues.append((f"Exactly {['two', 'three', 'four'][gap - 3]} people sit between {people[a]} and {people[b]}", lambda w, a=a, b=b, g=gap: abs(w[a] - w[b]) == g))
        if not ring:
            i = true.index(rng.choice([0, 7]))
            clues.append((f"{people[i]} sits at one of the two ends of the row", lambda w: w[i] in (0, 7)))
        picked = fewest_clues(rng, worlds, clues)
        if not picked or len(picked) < 5:
            continue
        k, (side, sign), a = rng.choice([1, 2, 3]), rng.choice([("left", left), ("right", -left)]), rng.randrange(8)
        seat = true[a] + sign * k
        if not ring and not 0 <= seat < 8:
            continue
        if not any(people[a] in c and people[true.index(seat % 8)] in c for c in picked):  # no single clue may give the answer away
            break
    group = rng.choice(["friends", "colleagues", "students"])
    where = (f"Eight {group}, {listed(people)}, sit around a circular table, equally spaced and all facing the centre. Left and right are from each person's own point of view as "
             "they face the centre.") if ring else (f"Eight {group}, {listed(people)}, are sitting in a row of 8 seats, all facing {rng.choice(['north', 'south'])}. Left and right are "
                                                    "from the point of view of the people seated, so the left end of the row is the end on their left.")
    return puzzle("seating", LEVEL, "name", f"{where} 'Second to the left of X' means two seats away on X's left, with exactly one person in between (similarly for third, and for "
                  f"the right).\n\n{numbered(picked)}\n\nWho sits {far[k]} to the {side} of {people[a]}?", people[true.index(seat % 8)])


# ---------------------------------------------------------------- scheduling: six people, six days, six cities
CITIES = "Delhi Jaipur Kochi Kolkata Mumbai Pune Indore Bhopal Lucknow Chennai Hyderabad Surat".split()
ORDERINGS = list(permutations(range(6)))


def solutions(clues):
    """Up to two (days of the people, days of the cities) that fit; clues = [(kind, text, test)], kind p, c or both."""
    ps = [p for p in ORDERINGS if all(t(p, None) for k, _, t in clues if k == "p")]
    cs = [c for c in ORDERINGS if all(t(None, c) for k, _, t in clues if k == "c")]
    both, found = [t for k, _, t in clues if k == "both"], []
    for p in ps:
        for c in cs:
            if all(t(p, c) for t in both):
                found.append((p, c))
                if len(found) == 2:
                    return found
    return found


def scheduling(rng):
    while True:
        people, cities, p, c = rng.sample(NAMES, 6), rng.sample(CITIES, 6), rng.choice(ORDERINGS), rng.choice(ORDERINGS)
        items = [("p", i, f"{people[i]}'s trip", p[i]) for i in range(6)] + [("c", i, f"the {cities[i]} trip", c[i]) for i in range(6)]
        clues = []
        for (k1, i, n1, d1), (k2, j, n2, d2) in permutations(items, 2):
            kind = k1 if k1 == k2 else "both"
            get = lambda P, C, k1=k1, i=i, k2=k2, j=j: ((P if k1 == "p" else C)[i], (P if k2 == "p" else C)[j])  # noqa: E731
            if d2 - d1 == 1:
                clues.append((kind, f"{n1} is on the day immediately before {n2}", lambda P, C, g=get: g(P, C)[1] - g(P, C)[0] == 1))
            if d1 < d2 and rng.random() < 0.4:
                clues.append((kind, f"{n1} is on an earlier day than {n2}", lambda P, C, g=get: g(P, C)[0] < g(P, C)[1]))
            if d2 - d1 == 3:
                clues.append((kind, f"There are exactly two days between {n1} and {n2}", lambda P, C, g=get: abs(g(P, C)[0] - g(P, C)[1]) == 3))
        for i, j in product(range(6), repeat=2):
            if p[i] == c[j]:
                clues.append(("both", f"{people[i]} goes to {cities[j]}", lambda P, C, i=i, j=j: P[i] == C[j]))
            elif rng.random() < 0.15:
                clues.append(("both", f"{people[i]} does not go to {cities[j]}", lambda P, C, i=i, j=j: P[i] != C[j]))
        for k, i, n, d in items:
            if rng.random() < 0.15:
                clues.append((k, f"{n} is on {DAYS[d]}", lambda P, C, k=k, i=i, d=d: (P if k == "p" else C)[i] == d))
            else:
                other = rng.choice([x for x in range(6) if x != d])
                clues.append((k, f"{n} is not on {DAYS[other]}", lambda P, C, k=k, i=i, d=other: (P if k == "p" else C)[i] != d))
        by = {k: [x for x in clues if x[0] == k] for k in ("p", "c", "both")}
        if min(map(len, by.values())) < 5:
            continue
        picked = rng.sample(by["p"], 4) + rng.sample(by["c"], 4) + rng.sample(by["both"], 5)
        if len(solutions(picked)) != 1:
            continue
        for x in rng.sample(picked, len(picked)):
            rest = [y for y in picked if y is not x]
            if len(solutions(rest)) == 1:
                picked = rest
        break
    rng.shuffle(picked)
    text = (f"Six friends, {listed(people)}, each take one trip this week, on six different days from Monday to Saturday (one trip per day). Each trip is to a different city: "
            f"{listed(cities)}. In the clues, \"earlier\" means on any earlier day, not necessarily the day just before; \"exactly two days between\" counts the days strictly in "
            f"between, in either order.\nClues:\n{numbered([t[0].upper() + t[1:] for _, t, _ in picked])}\n")
    i, kind = rng.randrange(6), rng.randrange(3)
    if kind == 0:
        return puzzle("scheduling", LEVEL, "name", f"{text}Who travels on {DAYS[p[i]]}?", people[i])
    if kind == 1:
        return puzzle("scheduling", LEVEL, "day", f"{text}On which day is {people[i]}'s trip?", DAYS[p[i]])
    return puzzle("scheduling", LEVEL, "word", f"{text}Which city does {people[i]} visit?", cities[c.index(p[i])])


# ---------------------------------------------------------------- series: three mixed together, or two with changing steps
def run(rng, kind, n):
    a, d, e = rng.randint(2, 40), rng.choice([-7, -5, -4, -3, 3, 4, 5, 6, 7, 8, 9]), rng.choice([1, 2, 3, 4])
    if kind == "steady":
        return [a + d * i for i in range(n)]
    if kind == "times":
        return [(2 + a % 5) * (2 + a % 2) ** i for i in range(n)]
    return [a + abs(d) * i + e * i * (i - 1) // 2 for i in range(n)]


def steady(v):
    return len({b - a for a, b in zip(v, v[1:])}) == 1


def series(rng):
    ask = rng.choice(["Find the next term of the sequence", "Complete the series", "What comes next in this series"])
    if rng.random() < 0.3:
        n, first, jump, grow = 6, rng.randint(1, 26), rng.randint(2, 5), rng.choice([0, 1])
        letters = [chr((first - 1 + jump * i + grow * i * (i - 1) // 2) % 26 + 65) for i in range(n + 1)]
        numbers = run(rng, "growing", n + 1)
        terms = [f"{x}{y}" for x, y in zip(letters, numbers)]
        return puzzle("series", LEVEL, "sequence", f"{ask}: {', '.join(terms[:-1])}, ?", terms[-1])
    while True:
        if rng.random() < 0.5:
            parts, shown = [run(rng, "steady", 5) for _ in range(3)], rng.randint(9, 11)
        else:
            parts, shown = [run(rng, "growing", 6), run(rng, rng.choice(["steady", "times", "growing"]), 6)], rng.randint(8, 9)
            rng.shuffle(parts)
        k = len(parts)
        terms = [parts[i % k][i // k] for i in range(shown + 1)]
        other = 5 - k
        if len({tuple(x[:3]) for x in parts}) == k and not steady(terms) and not all(steady(terms[i:shown:other]) for i in range(other)):
            return puzzle("series", LEVEL, "integer", f"{ask}: {', '.join(map(str, terms[:-1]))}, ?", terms[-1])


FAMILIES = {"arith": arith, "blood": blood, "calendar": calendar, "coding": coding, "direction": direction, "scheduling": scheduling, "seating": seating, "series": series}


def make(total, seed):
    rng, rows, used, names = random.Random(seed), [], set(), sorted(FAMILIES)
    while len(rows) < total:
        p = FAMILIES[names[len(rows) % len(names)]](rng)
        if p["question"] not in used:
            used.add(p["question"])
            rows.append(p)
    return rows


def main():
    total, out = int(sys.argv[1]), sys.argv[2]
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in make(total, seed=2027))
    print(f"wrote {total} harder puzzles to {out}")


if __name__ == "__main__":
    main()
