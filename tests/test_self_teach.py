"""Choosing puzzles, choosing which of the model's own solutions to learn from, and quick scoring."""
import helpers
import gzip
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter

sys.path.insert(0, os.path.join(helpers.ROOT, "train"))
import quick_test  # noqa: E402
import self_teach as st  # noqa: E402


def row(i="k1", family="arith", kind="integer", answer="5", source=st.KIT):
    return {"id": i, "family": family, "difficulty": 2, "answer_type": kind, "question": f"question {i}?", "answer": answer,
            "solution": f"Official.\nANSWER: {answer}", "source": source}


def tries(*pairs):
    return [{"text": t, "n_tokens": n} for t, n in pairs]


def good(tag, answer="5"):
    return f"Working {tag}.\nANSWER: {answer}"


class ChoosePuzzles(unittest.TestCase):
    def test_even_mix_without_mock_puzzles(self):
        kit = [{**row(f"{f}{d}{i}", f), "difficulty": d} for f in ("arith", "blood") for d in (1, 2, 3) for i in range(30)]
        mock = [{"question": kit[0]["question"].upper()}]
        pool = st.choose_puzzles(kit, per_kit_type=20, per_new_type=5, mock=mock)
        count = Counter(r["family"] for r in pool)
        self.assertEqual((count["arith"], count["blood"], count["knights"], len(count)), (20, 20, 5, 13))
        self.assertNotIn(kit[0]["question"], [r["question"] for r in pool])
        level = Counter(r["difficulty"] for r in pool if r["family"] == "arith")
        self.assertGreater(level[3], level[1])
        self.assertNotEqual(len({r["family"] for r in pool[:10]}), 1)  # shuffled, so stopping early stays balanced


class ChooseSolutions(unittest.TestCase):
    def test_keeps_the_two_shortest_right_ones(self):
        got = st.good_solutions(row(), tries((good("a"), 300), (good("b"), 100), (good("c"), 200), (good("d", "6"), 90)))
        self.assertEqual(got, [good("b"), good("c")])

    def test_drops_unfinished_and_no_working_answers_and_copies(self):
        got = st.good_solutions(row(), tries((good("cut off"), st.MAX_TOKENS), ("ANSWER: 5", 5), (good("b"), 100), (good("b"), 100)))
        self.assertEqual(got, [good("b")])

    def test_copies_that_differ_only_in_spacing_or_capitals_count_once(self):
        # the first Kaggle run stopped on this: the pair was kept here, then refused by check_training_data
        same = good("a").replace("Working", "working").replace(".\n", ".  \n\n")
        got = st.good_solutions(row(), tries((good("a"), 100), (same, 101), (good("b"), 200)))
        self.assertEqual(got, [good("a"), good("b")])

    def test_cuts_text_after_the_answer(self):
        self.assertEqual(st.good_solutions(row(), tries((good("a") + "\n\nHope this helps!", 100))), [good("a")])

    def test_easy_to_guess_answers_must_be_right_often(self):
        r = row(family="syllogism", kind="word", answer="both")
        lucky = tries((good("a", "both"), 100), *[(good(x, "none"), 100) for x in "bcd"])
        self.assertEqual(st.good_solutions(r, lucky), [])
        self.assertEqual(len(st.good_solutions(r, lucky + tries((good("e", "both"), 90), (good("f", "both"), 90)))), 2)

    def test_two_training_files_differ_only_in_official_solutions(self):
        rows = [row("k1"), row("k2"), row("n1", "knights", source="own")]
        gens = {"k1": tries((good("a"), 100)), "k2": tries((good("x", "9"), 100)), "n1": tries((good("x", "9"), 100))}
        own, mixed = st.training_files(rows, gens)
        self.assertEqual([r["solution"] for r in own], [good("a")])
        self.assertEqual(mixed[:1], own)
        self.assertEqual([r["solution"] for r in mixed[1:]], ["Official.\nANSWER: 5"])  # never one for our own generator's puzzles


class Teacher(unittest.TestCase):
    def test_fills_in_only_what_the_model_could_not_solve(self):
        rows = [row("k1"), row("k2"), row("k3")]
        own, _ = st.training_files(rows, {"k1": tries((good("a"), 100))})
        taught = st.add_teacher(rows, own, {"k1": tries((good("t"), 90)), "k2": tries((good("u"), 90), (good("wrong", "6"), 80))})
        self.assertEqual(taught[:1], own)
        self.assertEqual([(r["id"], r["solution"]) for r in taught[1:]], [("k2", good("u"))])
        self.assertIn("Qwen3-8B", taught[1]["source"])
        self.assertIn("Qwen3-1.7B", own[0]["source"])

    def test_small_count_answers_need_more_than_one_lucky_try(self):
        lucky = tries((good("a", "4"), 100), *[(good(x, "3"), 100) for x in "bcd"])
        for family in ("knight_moves", "water_jugs", "aiw"):
            self.assertEqual(st.good_solutions(row(family=family, answer="4"), lucky), [])


class AskAgain(unittest.TestCase):
    def test_only_puzzles_without_enough_solutions(self):
        rows = [row("k1"), row("k2")]
        gens = {"k1": tries((good("a"), 100), (good("b"), 100)), "k2": tries((good("a"), 100))}
        self.assertEqual([r["id"] for r in st.still_needed(rows, gens)], ["k2"])


class Commands(unittest.TestCase):
    """The real commands, with tests/fake_vllm standing in for the model."""

    def run_py(self, *args):
        env = {**os.environ, "PYTHONPATH": os.path.join(helpers.ROOT, "tests", "fake_vllm"), "PYTHONUTF8": "1"}
        run = subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, cwd=helpers.ROOT)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        return run.stdout

    def test_sample_shards_then_select(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(f"{d}/w/base")
            with open(f"{d}/w/base/config.json", "w") as f:
                f.write("{}")
            rows = [row(f"k{i}", answer=str(len(f"question k{i}?"))) for i in range(6)]
            st.write_jsonl(f"{d}/pool.jsonl", rows)
            for shard in "01":
                self.run_py("train/self_teach.py", "sample", "--pool", f"{d}/pool.jsonl", "--weights-dir", f"{d}/w", "--out", f"{d}/s{shard}.jsonl",
                            "--shard", f"{shard}/2", "--minutes", "5")
            gens = st.read_jsonl(f"{d}/s0.jsonl") + st.read_jsonl(f"{d}/s1.jsonl")
            self.assertEqual(Counter(g["id"] for g in gens), {f"k{i}": st.ROUND * st.ROUNDS for i in range(6)})
            out = self.run_py("train/self_teach.py", "select", "--pool", f"{d}/pool.jsonl", "--samples", f"{d}/s0.jsonl", f"{d}/s1.jsonl", "--out", d)
            self.assertEqual(len(st.read_jsonl(f"{d}/train_own.jsonl")), 0)  # the fake model shows no working
            self.assertEqual(len(st.read_jsonl(f"{d}/train_mixed.jsonl")), 6)
            self.assertIn("arith", out)

    def test_teacher_is_asked_only_about_unsolved_puzzles(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(f"{d}/w/base")
            with open(f"{d}/w/base/config.json", "w") as f:
                f.write("{}")
            st.write_jsonl(f"{d}/pool.jsonl", [row("k1"), row("k2"), row("k3")])
            st.write_jsonl(f"{d}/own.jsonl", [{"id": "k2", "n_tokens": 100, "text": good("a")}])
            self.run_py("train/self_teach.py", "sample", "--pool", f"{d}/pool.jsonl", "--weights-dir", f"{d}/w", "--out", f"{d}/t.jsonl",
                        "--unsolved-by", f"{d}/own.jsonl", "--rounds", "2")
            self.assertEqual(Counter(g["id"] for g in st.read_jsonl(f"{d}/t.jsonl")), {"k1": 2 * st.ROUND, "k3": 2 * st.ROUND})
            st.write_jsonl(f"{d}/t.jsonl", [{"id": "k1", "n_tokens": 100, "text": good("teacher")}])
            out = self.run_py("train/self_teach.py", "select", "--pool", f"{d}/pool.jsonl", "--samples", f"{d}/own.jsonl", "--teacher", f"{d}/t.jsonl", "--out", d)
            self.assertEqual([r["id"] for r in st.read_jsonl(f"{d}/train_own.jsonl")], ["k2"])
            self.assertEqual([r["id"] for r in st.read_jsonl(f"{d}/train_taught.jsonl")], ["k2", "k1"])
            self.assertIn("train_taught: 2 rows", out)

    def test_quick_test_writes_files_the_scorer_accepts(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(f"{d}/w/base")
            with open(f"{d}/w/base/config.json", "w") as f:
                f.write("{}")
            out = self.run_py("eval/quick_test.py", "--weights-dir", f"{d}/w", "--output-dir", f"{d}/out", "--tries", "4")
            self.assertEqual(len(st.read_jsonl(f"{d}/out/generations.jsonl")), 2400)
            self.assertIn("one try", out)


class QuickScore(unittest.TestCase):
    def test_sections_never_asked_are_left_out_but_gaps_count_as_wrong(self):
        labels = [{**row(i), "split": s} for i, s in (("a", "seen"), ("b", "seen"), ("c", "harder"))]
        table = quick_test.summary([{"id": "a", "text": good("x"), "n_tokens": 50}], 4, labels)
        self.assertEqual(table["one try"]["seen"], 0.5)
        self.assertNotIn("harder", table["one try"])

    def test_baseline_matches_the_saved_run(self):
        with gzip.open(os.path.join(helpers.ROOT, "logs", "mock_untouched_qwen3-1.7b.generations.jsonl.gz"), "rt", encoding="utf-8") as f:
            table = quick_test.summary([json.loads(line) for line in f], tries=4)
        self.assertAlmostEqual(table["one try"]["objective"], 0.238, places=2)  # the "1 try" row in report/baseline_and_voting.md
        self.assertLess(table["one try"]["seen"], table["vote"]["seen"])


if __name__ == "__main__":
    unittest.main()
