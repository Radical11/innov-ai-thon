"""Eleven puzzle types that are not in the organisers' data, for training only.

  python train/new_puzzles.py 1650 data/train/new_puzzles.jsonl

Every answer is worked out by trying all possibilities, and a puzzle is only used if exactly one answer fits. The files hold
no worked solutions: the model writes those itself (train/self_teach.py). None of these types is in our mock test.
"""
from __future__ import annotations

import json
import os
import random
import sys
from itertools import combinations, permutations, product

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "kit"))
from evaluate import ANSWER_FORMAT_HINT  # noqa: E402

NAMES = ("Aarav Aditi Ananya Arjun Bhavna Chirag Deepa Dhruv Esha Farhan Gauri Harsh Imran Isha Jaya Kabir Kavya Leela Manav Meera "
         "Mohan Neha Nikhil Nisha Omkar Pooja Pranav Priya Rahul Ravi Riya Rohan Sana Sneha Tara Tarun Uma Varun Vikram Zoya").split()


def puzzle(family, difficulty, answer_type, question, answer):
    return {"family": family, "difficulty": difficulty, "answer_type": answer_type,
            "question": f"{question} {ANSWER_FORMAT_HINT[answer_type]}", "answer": str(answer)}


def listed(items):
    return f"{', '.join(items[:-1])} and {items[-1]}"


def numbered(clues):
    return "\n".join(f"{i}. {c}." for i, c in enumerate(clues, 1))


def fewest_clues(rng, worlds, clues, more=0):
    """Pick true clues [(text, test)] until one world is left, then drop those not needed (keeping `more` spare ones)."""
    rng.shuffle(clues)
    picked, left = [], worlds
    for c in clues:
        smaller = [w for w in left if c[1](w)]
        if len(smaller) < len(left):
            picked.append(c)
            left = smaller
        if len(left) == 1:
            break
    else:
        return None
    for c in list(picked):
        rest = [x for x in picked if x is not c]
        if len(rest) >= 2 and sum(all(t(w) for _, t in rest) for w in worlds) == 1:
            if more:
                more -= 1
            else:
                picked = rest
    rng.shuffle(picked)
    return [text for text, _ in picked]


def which(first, second):
    return "both" if first and second else "I" if first else "II" if second else "none"


ASK_WHICH = ('Which of the two conclusions must be true? Reply "I" if only conclusion I must be true, "II" if only conclusion II must '
             'be true, "both" if both must be true, or "none" if no conclusion has to be true.')


# ---------------------------------------------------------------- truth-tellers and liars
def knights(rng, difficulty):
    n = 2 + difficulty
    while True:
        people = rng.sample(NAMES, n)
        liar = [rng.random() < 0.5 for _ in people]
        said = []
        for i in range(n):
            others = [j for j in range(n) if j != i]
            kind = rng.random()
            if kind < 0.55:
                j, guess = rng.choice(others), rng.random() < 0.5
                text, test = f"{people[j]} is a {'liar' if guess else 'truth-teller'}.", lambda w, j=j, g=guess: w[j] == g
            elif kind < 0.8 and n > 2:
                j, k = rng.sample(others, 2)
                text, test = f"{people[j]} and {people[k]} are of the same type.", lambda w, j=j, k=k: w[j] == w[k]
            else:
                k = rng.randint(1, n - 1)
                text = f"Exactly {k} of us {'is a liar' if k == 1 else 'are liars'}."
                test = lambda w, k=k: sum(w) == k  # noqa: E731
            said.append((text, test))
        if any(t(liar) == liar[i] for i, (_, t) in enumerate(said)):
            continue  # someone's statement doesn't match their type
        if sum(all(t(w) != w[i] for i, (_, t) in enumerate(said)) for w in product((False, True), repeat=n)) == 1:
            break
    place = rng.choice(["On an island, every person is either a truth-teller, who always tells the truth, or a liar, who always lies.",
                        "In a village, each person is either a truth-teller (always speaks the truth) or a liar (always lies).",
                        "Each member of a club is either a truth-teller, whose statements are all true, or a liar, whose statements are all false."])
    text = f"{place} You meet {listed(people)}.\n\n" + "\n".join(f'{p} says: "{t}"' for p, (t, _) in zip(people, said)) + "\n\n"
    odd = next((x for x in (True, False) if liar.count(x) == 1), None)
    if odd is not None and rng.random() < 0.6:
        return puzzle("knights", difficulty, "name", f"{text}Who is the only {'liar' if odd else 'truth-teller'}?", people[liar.index(odd)])
    return puzzle("knights", difficulty, "integer", f"{text}How many of them are liars?", sum(liar))


# ---------------------------------------------------------------- putting people in order
SCALES = [("compared their heights", "taller", "shorter", "tallest", "shortest"), ("compared their ages", "older", "younger", "oldest", "youngest"),
          ("compared their savings", "richer", "poorer", "richest", "poorest"), ("took part in a race", "faster", "slower", "fastest", "slowest")]


def rank_from_ends(rng, difficulty):
    top, bottom, name = rng.randint(4, 30), rng.randint(4, 30), rng.choice(NAMES)
    end = lambda n: "th" if n % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")  # noqa: E731
    return puzzle("ranking", difficulty, "integer", f"In a class, {name} is ranked {top}{end(top)} from the top and {bottom}{end(bottom)} from "
                  f"the bottom. No two students share a rank. How many students are in the class?", top + bottom - 1)


def ranking(rng, difficulty):
    if difficulty == 1 and rng.random() < 0.3:
        return rank_from_ends(rng, difficulty)
    n = 3 + difficulty
    did, more, less, most, least = rng.choice(SCALES)
    worlds = list(permutations(range(n)))  # w[i] = place of person i; 0 is the most
    while True:
        people, true = rng.sample(NAMES, n), rng.choice(worlds)
        clues = []
        for a, b in combinations(range(n), 2):
            if true[a] > true[b]:
                a, b = b, a
            if abs(true[a] - true[b]) < 3:
                text = f"{people[a]} is {more} than {people[b]}" if rng.random() < 0.5 else f"{people[b]} is {less} than {people[a]}"
                clues.append((text, lambda w, a=a, b=b: w[a] < w[b]))
        for m, a, b in permutations(range(n), 3):
            if true[a] < true[m] < true[b] and rng.random() < 0.2:
                if rng.random() < 0.5:
                    text = f"{people[m]} is {less} than {people[a]} but {more} than {people[b]}"
                    clues.append((text, lambda w, m=m, a=a, b=b: w[a] < w[m] < w[b]))
        if difficulty > 1:
            for i in rng.sample(range(n), 2):
                up = rng.random() < 0.5
                k = true[i] if up else n - 1 - true[i]
                clues.append((f"Exactly {k} {'person is' if k == 1 else 'people are'} {more if up else less} than {people[i]}",
                              lambda w, i=i, p=true[i]: w[i] == p))
        picked = fewest_clues(rng, worlds, clues)
        if picked:
            break
    # the clue wording "more/less" keeps the direction clear for every scale
    text = f"{listed(people)} {did}. No two of them are equal.\n\n{numbered(picked)}\n\n"
    if rng.random() < 0.3:
        i = rng.randrange(n)
        return puzzle("ranking", difficulty, "integer", f"{text}How many people are {more} than {people[i]}?", true[i])
    spot, up = rng.randrange(0, min(3, n - 1)), rng.random() < 0.5
    place = spot if up else n - 1 - spot
    return puzzle("ranking", difficulty, "name", f"{text}Who is the {['', 'second ', 'third '][spot]}{most if up else least}?",
                  people[true.index(place)])


# ---------------------------------------------------------------- syllogisms
GROUPS = ("artists bakers boxers cyclists dancers doctors drivers farmers gamers judges lawyers painters pilots poets runners "
          "sailors singers students swimmers teachers writers").split()


def _worlds(k):
    """Every way to say which kinds of thing exist, as bit masks; kind m belongs to group g if bit g of m is set."""
    kinds = range(1, 2 ** k)
    has = [sum(1 << m for m in kinds if m >> g & 1) for g in range(k)]
    return has, [w << 1 for w in range(1, 2 ** (2 ** k - 1)) if all((w << 1) & h for h in has)]


WORLDS = {}


def syllogism(rng, difficulty):
    k = 3 if difficulty < 3 else 4
    has, worlds = WORLDS.setdefault(k, None) or WORLDS.__setitem__(k, _worlds(k)) or WORLDS[k]
    tests = {"All {} are {}.": lambda w, a, b: not w & has[a] & ~has[b], "No {} are {}.": lambda w, a, b: not w & has[a] & has[b],
             "Some {} are {}.": lambda w, a, b: bool(w & has[a] & has[b]), "Some {} are not {}.": lambda w, a, b: bool(w & has[a] & ~has[b])}
    forms, want = list(tests), rng.choice(["I", "II", "both", "none"])
    while True:
        names, order = rng.sample(GROUPS, k), rng.sample(range(k), k)
        premises = []
        for a, b in zip(order, order[1:]):
            if rng.random() < 0.35:
                a, b = b, a
            premises.append((rng.choices(forms, [5, 2, 3, 1])[0], a, b))
        left = [w for w in worlds if all(tests[f](w, a, b) for f, a, b in premises)]
        if not left:
            continue
        ends = [(f, a, b) for f in forms for a, b in permutations(range(k), 2) if (f, a, b) not in premises
                and not (f == "All {} are {}." and False) and {a, b} not in [{x, y} for _, x, y in premises]]
        sure = [e for e in ends if all(tests[e[0]](w, *e[1:]) for w in left)]
        unsure = [e for e in ends if e not in sure]
        need = {"I": (sure, unsure), "II": (unsure, sure), "both": (sure, sure), "none": (unsure, unsure)}[want]
        if not need[0] or not need[1]:
            continue
        first, second = rng.choice(need[0]), rng.choice(need[1])
        if first != second:
            break
    say = lambda s: s[0].format(names[s[1]], names[s[2]])  # noqa: E731
    text = "\n".join(map(say, premises))
    return puzzle("syllogism", difficulty, "word", f"Take the statements below as true, even if they seem odd. Every group mentioned has at least one "
                  f"member, and \"some\" means at least one.\n\nStatements:\n{text}\n\nConclusions:\nI. {say(first)}\nII. {say(second)}\n\n"
                  f"{ASK_WHICH}", want)


# ---------------------------------------------------------------- chains of inequalities
COMPARE = {"<": lambda x, y: x < y, ">": lambda x, y: x > y, "=": lambda x, y: x == y, "≤": lambda x, y: x <= y, "≥": lambda x, y: x >= y}


def inequality(rng, difficulty):
    n = 3 + difficulty
    want = rng.choice(["I", "II", "both", "none"])
    while True:
        names = rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", n)
        lean = rng.choice([[4, 1, 1, 3, 0], [1, 4, 1, 0, 3], [2, 2, 1, 2, 2]])
        signs = rng.choices(list(COMPARE), lean, k=n - 1)
        values = [v for v in product(range(n), repeat=n) if all(COMPARE[s](v[i], v[i + 1]) for i, s in enumerate(signs))]
        ends = [(i, s, j) for i, j in permutations(range(n), 2) if abs(i - j) > 1 for s in COMPARE]
        sure = [e for e in ends if all(COMPARE[e[1]](v[e[0]], v[e[2]]) for v in values)]
        unsure = [e for e in ends if e not in sure and e[1] != "="]
        need = {"I": (sure, unsure), "II": (unsure, sure), "both": (sure, sure), "none": (unsure, unsure)}[want]
        if not need[0] or not need[1]:
            continue
        first, second = rng.choice(need[0]), rng.choice(need[1])
        if {first[0], first[2]} != {second[0], second[2]}:
            break
    cut = rng.randint(1, n - 2) if difficulty > 1 else 0  # split the chain into two statements that share a letter
    join = lambda i, j: names[i] + "".join(f" {signs[x]} {names[x + 1]}" for x in range(i, j))  # noqa: E731
    parts = [join(0, cut), join(cut, n - 1)] if cut else [join(0, n - 1)]
    rng.shuffle(parts)
    say = lambda e: f"{names[e[0]]} {e[1]} {names[e[2]]}"  # noqa: E731
    return puzzle("inequality", difficulty, "word", f"The statements below are true.\n\nStatements: {', '.join(parts)}\n\nConclusions:\n"
                  f"I. {say(first)}\nII. {say(second)}\n\n{ASK_WHICH}", want)


# ---------------------------------------------------------------- made-up and swapped operations
def operators(rng, difficulty):
    if rng.random() < 0.4:
        signs = ["+", "−", "×"]
        while True:
            means = dict(zip(signs, rng.sample(signs, 3)))
            if any(a != b for a, b in means.items()):
                break
        nums = [rng.randint(2, 12) for _ in range(2 + difficulty)]
        shown = " ".join(f"{x} {rng.choice(signs)}" for x in nums[:-1]) + f" {nums[-1]}"
        value = eval("".join(means.get(c, c) for c in shown).replace("×", "*").replace("−", "-"))
        rules = ", ".join(f"'{a}' stands for '{b}'" for a, b in means.items())
        return puzzle("operators", difficulty, "integer", f"In a puzzle book, {rules}. After replacing the signs, the usual order of operations "
                      f"applies (multiplication first). What is the value of {shown}?", value)

    def rule():
        p, q, r = rng.randint(1, 4), rng.randint(1, 4), rng.randint(1, 9)
        name = lambda k, x: x if k == 1 else f"{k}{x}"  # noqa: E731
        return rng.choice([(f"{name(p, 'a')} + {name(q, 'b')}", lambda a, b: p * a + q * b), (f"{name(p + 1, 'a')} − {name(q, 'b')}", lambda a, b: (p + 1) * a - q * b),
                           (f"a × b + {r}", lambda a, b: a * b + r), (f"a × b − {name(q, 'a')}", lambda a, b: a * b - q * a),
                           (f"{name(p, 'a')} + {name(q, 'b')} − {r}", lambda a, b: p * a + q * b - r)])
    first, second = ("◊", *rule()), ("★", *rule())
    x, y, z, t = (rng.randint(2, 9) for _ in range(4))
    if difficulty == 1:
        used, shown, value = [first], f"{x} ◊ {y}", first[2](x, y)
    elif difficulty == 2:
        used = [first]
        shown, value = rng.choice([(f"({x} ◊ {y}) ◊ {z}", first[2](first[2](x, y), z)), (f"{x} ◊ ({y} ◊ {z})", first[2](x, first[2](y, z)))])
    else:
        used = [first, second]
        shown, value = rng.choice([(f"({x} ◊ {y}) ★ ({z} ◊ {t})", second[2](first[2](x, y), first[2](z, t))),
                                   (f"({x} ★ {y}) ◊ ({z} ★ {t})", first[2](second[2](x, y), second[2](z, t)))])
    rules = " and ".join(f"a {s} b = {r}" for s, r, _ in used)
    intro = rng.choice(["For any two numbers a and b, define", "A new operation works on two numbers a and b:"]) if len(used) == 1 else "For any two numbers a and b, define"
    rules = rules.replace(" and a ★", ", and a ★")
    return puzzle("operators", difficulty, "integer", f"{intro} {rules}. What is the value of {shown}?", value)


# ---------------------------------------------------------------- following swaps
THINGS = "red-ball blue-ball lamp book kite drum watch cap flute mango coin torch key bell scarf clock".split()


def tracking(rng, difficulty):
    n, swaps = 2 + difficulty, 2 * difficulty + 1
    people, things = rng.sample(NAMES, n), rng.sample(THINGS[2:], n)
    has, lines, last = dict(zip(people, things)), [], None
    while len(lines) < swaps:
        pair = rng.sample(people, 2)
        if set(pair) == last:
            continue
        last = set(pair)
        has[pair[0]], has[pair[1]] = has[pair[1]], has[pair[0]]
        lines.append(f"{'First' if not lines else 'Then' if len(lines) < swaps - 1 else 'Finally'}, {pair[0]} and {pair[1]} swap what they are holding.")
    start = listed([f"{p} has the {t}" for p, t in zip(people, things)])
    text = f"{len(people)} friends each hold one thing. At the start, {start}. {' '.join(lines)}"
    who = rng.choice(people)
    if rng.random() < 0.5:
        return puzzle("tracking", difficulty, "name", f"{text} Who has the {has[who]} at the end?", who)
    return puzzle("tracking", difficulty, "word", f"{text} What does {who} have at the end?", has[who])


# ---------------------------------------------------------------- if-then conditions
def conditions(rng, difficulty):
    n = 3 + difficulty
    worlds = list(product((False, True), repeat=n))
    while True:
        people, true = rng.sample(NAMES, n), rng.choice(worlds)
        clues = []
        for a, b in permutations(range(n), 2):
            for yes in (True, False):
                clues.append((f"If {people[a]} comes, then {people[b]} {'comes' if yes else 'does not come'}", lambda w, a=a, b=b, y=yes: not w[a] or w[b] == y))
            if a < b:
                clues.append((f"Exactly one of {people[a]} and {people[b]} comes", lambda w, a=a, b=b: w[a] != w[b]))
                clues.append((f"At least one of {people[a]} and {people[b]} comes", lambda w, a=a, b=b: w[a] or w[b]))
        clues = [c for c in clues if c[1](true)]
        rng.shuffle(clues)
        i = rng.randrange(n)
        fact = (f"{people[i]} {'comes' if true[i] else 'does not come'}", lambda w: w[i] == true[i])
        start = [w for w in worlds if fact[1](w)]
        picked = fewest_clues(rng, start, clues)
        if picked:
            break
    picked.insert(rng.randint(0, len(picked)), fact[0])
    text = f"A host wants to know whether {listed(people)} will come to a party. These facts are all true.\n\n{numbered(picked)}\n\n"
    odd = next((x for x in (True, False) if true.count(x) == 1), None)
    if odd is not None and rng.random() < 0.6:
        return puzzle("conditions", difficulty, "name", f"{text}Who is the only person who {'comes' if odd else 'does not come'}?", people[true.index(odd)])
    return puzzle("conditions", difficulty, "integer", f"{text}How many of these {n} people come to the party?", sum(true))


# ---------------------------------------------------------------- counting numbers
def counting(rng, difficulty):
    lo = rng.randint(1, 40) if difficulty < 3 else rng.randint(50, 300)
    hi = lo + rng.randint(20, 40) * (1 + difficulty)
    x, y = rng.sample(range(2, 10), 2)
    s, d = rng.randint(4, 14), rng.randint(1, 9)
    kinds = [(f"are divisible by {x} but not by {y}", lambda n: n % x == 0 and n % y != 0),
             (f"are divisible by both {x} and {y}", lambda n: n % x == 0 and n % y == 0),
             (f"are divisible by {x} or {y} (or both)", lambda n: n % x == 0 or n % y == 0),
             (f"have digits that add up to {s}", lambda n: sum(map(int, str(n))) == s), (f"contain the digit {d} at least once", lambda n: str(d) in str(n))]
    while True:
        text, test = rng.choice(kinds)
        answer = sum(map(test, range(lo, hi + 1)))
        if answer:
            return puzzle("counting", difficulty, "integer", f"How many whole numbers from {lo} to {hi} (both included) {text}?", answer)


# ---------------------------------------------------------------- ages
def ages(rng, difficulty):
    while True:
        people = rng.sample(NAMES, 2 if difficulty < 3 else 3)
        age = {p: rng.randint(4, 60) for p in people}
        a, b = people[:2]
        if age[a] <= age[b]:
            continue
        clues = []
        years = lambda k: f"{k} year{'s' * (k != 1)}"  # noqa: E731
        if difficulty == 1 and age[a] % age[b] == 0:
            clues.append(f"{a} is {age[a] // age[b]} times as old as {b}")
        elif difficulty > 1:
            later = [t for t in range(1, 21) if (age[a] + t) % (age[b] + t) == 0 and age[a] + t > age[b] + t]
            if later:
                t = rng.choice(later)
                clues.append(f"In {years(t)}, {a} will be {(age[a] + t) // (age[b] + t)} times as old as {b}")
        if not clues:
            continue
        if difficulty == 3:
            c = people[2]
            if age[c] == age[b]:
                continue
            older, younger = (c, b) if age[c] > age[b] else (b, c)
            clues.append(f"{older} is {years(age[older] - age[younger])} older than {younger}")
        if rng.random() < 0.5 or difficulty == 3:
            clues.append(f"Their ages add up to {sum(age.values())}")
        else:
            clues.append(f"{a} is {years(age[a] - age[b])} older than {b}")
        break
    rng.shuffle(clues)
    return puzzle("ages", difficulty, "integer", f"The ages of {listed(people)} are whole numbers of years.\n\n{numbered(clues)}\n\n"
                  f"How old is {rng.choice(people)} now?", 0) | {"_age": age}


def ages_with_answer(rng, difficulty):
    p = ages(rng, difficulty)
    age = p.pop("_age")
    who = p["question"].split("How old is ")[1].split()[0]
    return p | {"answer": str(age[who])}


# ---------------------------------------------------------------- reading a table
def table(rng, difficulty):
    people, columns = rng.sample(NAMES, 2 + difficulty), rng.sample(["Maths", "Science", "English", "Hindi", "History", "Art"], 1 + difficulty)
    while True:
        marks = {p: [rng.randint(11, 99) for _ in columns] for p in people}
        totals = {p: sum(m) for p, m in marks.items()}
        if len(set(totals.values())) == len(people):
            break
    grid = "\n".join([" | ".join(["Name", *columns])] + [" | ".join([p, *map(str, m)]) for p, m in marks.items()])
    text = f"The table shows the marks of {len(people)} students.\n\n{grid}\n\n"
    kind = rng.randrange(3)
    if kind == 0:
        high = rng.random() < 0.5
        return puzzle("table", difficulty, "name", f"{text}Who has the {'highest' if high else 'lowest'} total?", (max if high else min)(totals, key=totals.get))
    if kind == 1:
        a, b = rng.sample(people, 2)
        return puzzle("table", difficulty, "integer", f"{text}What is the difference between {a}'s total and {b}'s total? Give a positive number.", abs(totals[a] - totals[b]))
    (i, x), (j, y) = ((c, rng.randint(25, 65)) for c in rng.sample(range(len(columns)), 2))
    return puzzle("table", difficulty, "integer", f"{text}How many students scored more than {x} in {columns[i]} and more than {y} in {columns[j]}?",
                  sum(m[i] > x and m[j] > y for m in marks.values()))


# ---------------------------------------------------------------- overlapping groups
def sets(rng, difficulty):
    likes = rng.sample(["tea", "coffee", "juice", "milk", "lassi", "cricket", "hockey", "tennis", "chess", "music"], 2 if difficulty < 3 else 3)
    people = rng.choice(["students", "workers", "guests", "members"])
    if difficulty < 3:
        only_a, only_b, both, none = (rng.randint(3, 40) for _ in range(4))
        total, (a, b) = only_a + only_b + both + none, likes
        head = f"In a group of {total} {people}, {only_a + both} like {a} and {only_b + both} like {b}."
        if difficulty == 1:
            return puzzle("sets", 1, "integer", f"{head} Also, {both} like {a} and {b}. How many {people} like neither of the two?", none)
        return puzzle("sets", 2, "integer", f"{head} Also, {none} like none of them. How many {people} like both?", both)
    part = {k: rng.randint(2, 20) for r in range(4) for k in combinations(likes, r)}
    count = lambda *need: sum(v for k, v in part.items() if set(need) <= set(k))  # noqa: E731
    one = ", ".join(f"{count(x)} like {x}" for x in likes)
    two = ", ".join(f"{count(*k)} like {k[0]} and {k[1]}" for k in combinations(likes, 2))
    return puzzle("sets", 3, "integer", f"In a group of {sum(part.values())} {people}, {one}. Of these, {two}, and {count(*likes)} like {likes[0]}, "
                  f"{likes[1]} and {likes[2]}. Each number includes everyone who likes those things, whatever else they like. "
                  f"How many {people} like none of the three?", part[()])


FAMILIES = {"knights": knights, "ranking": ranking, "syllogism": syllogism, "inequality": inequality, "operators": operators, "tracking": tracking,
            "conditions": conditions, "counting": counting, "ages": ages_with_answer, "table": table, "sets": sets}
MIX = (1, 2, 2, 3, 3)  # difficulties, in turn: few easy ones


def make(total, seed):
    rng, rows, used, names, tries = random.Random(seed), [], set(), sorted(FAMILIES), 0
    while len(rows) < total:
        family = names[len(rows) % len(names)]
        p = FAMILIES[family](rng, MIX[len(rows) // len(names) % len(MIX)])
        if p["question"] not in used:
            used.add(p["question"])
            rows.append({"id": f"new-{seed}-{len(rows):05d}", **p, "source": "own generator: train/new_puzzles.py"})
    return rows


def main():
    total, out = int(sys.argv[1]), sys.argv[2]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in make(total, seed=1))
    print(f"wrote {total} puzzles to {out}")


if __name__ == "__main__":
    main()
