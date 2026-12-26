"""Puzzle types used ONLY in our mock hidden test. Nobody may train on these.

Families: machine (input-output machines), cubes (painted blocks and dice), letters (letter arithmetic).
Each function returns one puzzle with exactly one correct answer, found by trying every possibility.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import permutations, product

HINT = {"integer": "Answer with just the integer.", "word": "Answer with just the word."}


def puzzle(family, difficulty, answer_type, question, answer):
    return {"family": family, "difficulty": difficulty, "answer_type": answer_type,
            "question": f"{question} {HINT[answer_type]}", "answer": str(answer)}


# ---------------------------------------------------------------- arrangement machine
WORDS = ("apple bridge candle dragon engine forest garden hammer island jacket kettle ladder market needle orange "
         "pencil quiver ribbon silver tunnel umbrella velvet window yellow zebra").split()
# A rule = (which ends get filled, which item goes first, shift or swap).
RULES = list(product(("left", "right", "left-right", "right-left"), ("smallest", "largest"), ("shift", "swap")))


def machine_steps(items, rule):
    ends, first, mode = rule
    waiting, line, steps = sorted(items, reverse=first == "largest"), list(items), []
    lo, hi, turn = 0, len(items) - 1, 0
    while waiting:
        side = ends.split("-")[turn % len(ends.split("-"))]
        # with two ends, the second end takes the opposite extreme
        item = waiting.pop(0) if "-" not in ends or turn % 2 == 0 else waiting.pop()
        spot, turn = (lo if side == "left" else hi), turn + 1
        lo, hi = (lo + 1, hi) if side == "left" else (lo, hi - 1)
        at = line.index(item)
        if at == spot:
            continue  # already in place: no step is used
        if mode == "swap":
            line[at], line[spot] = line[spot], line[at]
        else:
            line.insert(spot, line.pop(at))
        steps.append(list(line))
    return steps


def machine(rng, difficulty):
    size = {1: 5, 2: 6, 3: 7}[difficulty]
    use_words = rng.random() < 0.4
    while True:
        pick = lambda: rng.sample(WORDS if use_words else range(11, 99), size)  # noqa: E731
        rule = rng.choice(RULES[:8] if difficulty == 1 else RULES[8:])
        shown, asked = pick(), pick()
        steps = machine_steps(shown, rule)
        if len(steps) < size - 2:
            continue
        fits = [machine_steps(asked, r) for r in RULES if machine_steps(shown, r) == steps]
        if rng.random() < 0.3:
            answers, kind = {len(f) for f in fits}, "integer"
            query = "how many steps does the machine need to finish arranging the line?"
        else:
            shortest = min(map(len, fits))
            if shortest < 2:
                continue
            step, pos = rng.randint(2, shortest), rng.randint(1, size)
            answers, kind = {f[step - 1][pos - 1] for f in fits}, "word" if use_words else "integer"
            query = f"which {'word' if use_words else 'number'} is at position {pos} from the left after step {step}?"
        if len(answers) == 1:
            break
    thing = "words" if use_words else "numbers"
    intro = rng.choice([f"A machine rearranges a line of {thing} step by step, always following the same rule.",
                        f"An arrangement machine takes a line of {thing} and reorders it using one fixed rule.",
                        f"A sorting machine is given a row of {thing}. It works in steps and never changes its rule."])
    text = lambda line: " ".join(map(str, line))  # noqa: E731
    listing = "\n".join(f"Step {i}: {text(s)}" for i, s in enumerate(steps, 1))
    return puzzle("machine", difficulty, kind,
                  f"{intro} An item that is already in its correct place does not use up a step.\n\nExample\nInput: {text(shown)}\n"
                  f"{listing}\nStep {len(steps)} is the last step, because the line is now fully arranged.\n\n"
                  f"The machine is then given a new line.\nInput: {text(asked)}\n\nUsing the same rule, {query}", answers.pop())


# ---------------------------------------------------------------- cubes and dice
def painted_block(rng, difficulty):
    top = 3 + difficulty
    while True:
        a, b, c = (rng.randint(2, top + 1) for _ in range(3))
        bare = rng.choice([""] if difficulty == 1 else ["bottom", "top and bottom"])
        painted = Counter()
        for x, y, z in product(range(a), range(b), range(c)):
            faces = [x == 0, x == a - 1, y == 0, y == b - 1, z == 0 and "bottom" not in bare, z == c - 1 and "top" not in bare]
            painted[sum(faces)] += 1
        k = rng.choice([0, 1, 2, 3])
        if painted[k]:
            break
    colour = rng.choice(["red", "blue", "green", "yellow"])
    except_part = f" except its {bare} {'faces' if 'and' in bare else 'face'}" if bare else ""
    faces_word = "face" if k == 1 else "faces"
    opening = rng.choice([
        f"A solid wooden block is {a} cm long, {b} cm wide and {c} cm high. It is painted {colour} on every face{except_part},",
        f"All faces of a solid block that is {a} cm long, {b} cm wide and {c} cm high are painted {colour}{except_part},"])
    return puzzle("cubes", difficulty, "integer",
                  f"{opening} and then cut into cubes of side 1 cm. How many of the small cubes have exactly {k} {colour} {faces_word}?",
                  painted[k])


# Faces are numbered 0 top, 1 bottom, 2 front, 3 back, 4 right, 5 left.
def _turns():
    spin = lambda f: (f[0], f[1], f[4], f[5], f[3], f[2])  # turn about the vertical axis  # noqa: E731
    tip = lambda f: (f[2], f[3], f[1], f[0], f[4], f[5])  # tip the front face up to the top  # noqa: E731
    found, todo = set(), [tuple(range(6))]
    while todo:
        f = todo.pop()
        if f not in found:
            found.add(f)
            todo += [spin(f), tip(f)]
    return sorted(found)


TURNS = _turns()


@lru_cache(maxsize=None)
def every_die(marks):
    """[(die, every corner view it can show)] for all 720 ways to mark a cube."""
    return [(d, frozenset((d[t[0]], d[t[2]], d[t[4]]) for t in TURNS)) for d in permutations(marks)]


def dice_views(rng, difficulty):
    use_colours = difficulty == 3 or rng.random() < 0.3
    marks = ["red", "blue", "green", "yellow", "white", "black"] if use_colours else ["1", "2", "3", "4", "5", "6"]
    every = every_die(tuple(marks))
    while True:
        die, seen = rng.choice(every)
        views = rng.sample(sorted(seen), 2 if difficulty > 1 else 3)
        ask = rng.choice(marks)
        opposite = {d[d.index(ask) ^ 1] for d, s in every if set(views) <= s}
        if len(opposite) == 1:
            break
    listing = "\n".join(f"View {i}: {t} on top, {f} at the front and {r} on the right" for i, (t, f, r) in enumerate(views, 1))
    note = "" if use_colours else " Opposite faces do not have to add up to 7."
    target = f"the face marked {ask}" if not use_colours or rng.random() < 0.5 else ask
    return puzzle("cubes", difficulty, "word" if use_colours else "integer",
                  f"The six faces of a cube are marked {', '.join(marks[:-1])} and {marks[-1]}, one mark on each face.{note} "
                  f"The same cube is seen in {len(views)} different positions.\n{listing}\nWhich mark is opposite {target}?",
                  opposite.pop())


ROLL = {"north": lambda t, n, e: (7 - n, t, e), "south": lambda t, n, e: (n, 7 - t, e),
        "east": lambda t, n, e: (7 - e, n, t), "west": lambda t, n, e: (e, n, 7 - t)}


def rolling_die(rng, difficulty):
    top = rng.randint(1, 6)
    north = rng.choice([x for x in range(1, 7) if x not in (top, 7 - top)])
    east = rng.choice([x for x in range(1, 7) if x not in (top, 7 - top, north, 7 - north)])
    moves = [rng.choice(list(ROLL)) for _ in range(2 + difficulty)]
    state = (top, north, east)
    for m in moves:
        state = ROLL[m](*state)
    return puzzle("cubes", difficulty, "integer",
                  f"On a die, the numbers on opposite faces add up to 7. The die rests on a table with {top} on top, {north} facing north "
                  f"and {east} facing east. It is rolled {', '.join(moves[:-1])} and then {moves[-1]}. Each roll tips it over one edge "
                  f"onto the next face, without slipping or twisting. Which number is on top now?", state[0])


def cubes(rng, difficulty):
    return rng.choice([painted_block, dice_views, rolling_die])(rng, difficulty)


# ---------------------------------------------------------------- letter arithmetic
SIGN = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "\u00d7": lambda x, y: x * y}


def _shape(*numbers):
    """1213 -> (0, 1, 0, 2): equal shapes mean the same letters fit."""
    first = {}
    return tuple(first.setdefault(ch, len(first)) for n in numbers for ch in f"{n} ")


@lru_cache(maxsize=None)
def shape_counts(op, xs, ys):
    """How many sums share each letter pattern."""
    return Counter(_shape(i, j, SIGN[op](i, j)) for i in xs for j in ys if SIGN[op](i, j) > 0)


def letters(rng, difficulty):
    while True:
        op = rng.choice("+-" if difficulty == 1 else "+-\u00d7")
        xs, ys = range(10, 100), range(10, 100)
        if op == "\u00d7":
            ys = range(2, 10)
        elif difficulty == 3:
            xs = range(100, 1000)
        x, y = rng.choice(xs), rng.choice(ys)
        z = SIGN[op](x, y)
        if z < 1 or len(set(f"{x}{y}{z}")) > 6:
            continue
        if shape_counts(op, xs, ys)[_shape(x, y, z)] == 1:  # no other sum fits these letters
            break
    digits = sorted(set(f"{x}{y}{z}"))
    code = dict(zip(digits, rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", len(digits))))
    a, b, c = ("".join(code[d] for d in str(n)) for n in (x, y, z))
    if difficulty == 1 or rng.random() < 0.6:
        digit = rng.choice(digits)
        ask, answer = f"Which digit does {rng.choice(['the letter ', ''])}{code[digit]} stand for?", int(digit)
    else:
        picked = rng.sample([d for d in digits if d != "0"], 2)
        ask, answer = f"What number does the word {''.join(code[d] for d in picked)} stand for?", int("".join(picked))
    intro = rng.choice(["In this sum, each letter stands for a digit from 0 to 9.",
                        "Each letter in the calculation below replaces one digit (0 to 9).",
                        "The digits of a calculation have been replaced by letters."])
    return puzzle("letters", difficulty, "integer",
                  f"{intro} The same letter always means the same digit, different letters mean different digits, and no number "
                  f"starts with 0.\n\n{a} {op} {b} = {c}\n\n{ask}", answer)


FAMILIES = {"machine": machine, "cubes": cubes, "letters": letters}
