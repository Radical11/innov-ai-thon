"""Turning the two public puzzle sets into our training format."""
import helpers
import json
import os
import sys
import unittest
from collections import Counter

sys.path[:0] = [os.path.join(helpers.ROOT, d) for d in ("train", "eval", "kit")]
import public_puzzles as pp  # noqa: E402
from check_training_data import TEST_ONLY_FAMILIES, same_text  # noqa: E402
from evaluate import ANSWER_FORMAT_HINT, normalize_answer  # noqa: E402

POOL = os.path.join(helpers.ROOT, "data", "train", "public.jsonl")


def udgam(family, question, answer, kind="integer", i="x"):
    return {"id": f"{family}-{i}", "family": family, "question": question, "answer": answer, "answer_type": kind}


def nvidia(family, question, answer, i="x"):
    return {"uuid": str(i), "question": question, "answer": answer, "metadata": {"source_dataset": family}}


class Convert(unittest.TestCase):
    def test_official_wording_replaces_theirs(self):
        got = pp.from_udgam(udgam("shortest_route", "How far? Answer with the number of km only.", "17"))
        self.assertEqual(got["question"], "How far? Answer with just the integer.")
        self.assertEqual((got["family"], got["answer"], got["answer_type"]), ("shortest_route", "17", "integer"))
        self.assertIn("CC BY 4.0", got["source"])

    def test_requests_to_show_no_working_are_removed(self):
        for text in ("Respond only with the word that describes their relationship.", "Answer with a single word."):
            got = pp.from_nvidia(nvidia("family_relationships", f"What is Elizabeth to Lily? {text}", "mother-in-law"))
            self.assertEqual(got["question"], "What is Elizabeth to Lily? Answer with just the word.")
        got = pp.from_nvidia(nvidia("simple_geometry", "What is the angle?Return only the angle as your answer.Do not give the units in your answer.", "31"))
        self.assertEqual(got["question"], "What is the angle? Answer with just the integer.")

    def test_a_missing_full_stop_is_added(self):
        got = pp.from_nvidia(nvidia("simple_equations", "Find e: 16*e + 20 = 1316", "81"))
        self.assertEqual(got["question"], "Find e: 16*e + 20 = 1316. Answer with just the integer.")

    def test_answer_types_follow_the_answer(self):
        cases = (("calendar_arithmetic", "Friday", "day"), ("calendar_arithmetic", "20", "integer"), ("time_intervals", "05:26", "time"),
                 ("base_conversion", "3b8", "sequence"), ("zebra_puzzles", "alice", "name"), ("caesar_cipher", "COME AND SEE", "sequence"))
        for family, answer, kind in cases:
            self.assertEqual(pp.from_nvidia(nvidia(family, "Q?", answer))["answer_type"], kind)

    def test_unsuitable_puzzles_are_left_out(self):
        for family, answer in (("calendar_arithmetic", "Yes"), ("time_intervals", "3 days, 00:00"), ("caesar_cipher", "LONG " * 12),
                               ("cryptarithm", "A=1"), ("color_cube_rotation", "cyan"), ("number_sorting", "['1']")):
            self.assertIsNone(pp.from_nvidia(nvidia(family, "Q?", answer)), family)
        self.assertIsNone(pp.from_udgam(udgam("cryptarithm", "AB + BA = CDC", "1")))


class Choose(unittest.TestCase):
    def test_even_repeatable_and_free_of_mock_puzzles(self):
        u = [udgam("shortest_route", f"Route {i}? Answer with the number only.", "1", i=i) for i in range(30)]
        n = [nvidia("aiw", f"Sisters {i}?", "2", i=i) for i in range(5)]
        mock = [{"question": "route 3? answer with just the integer."}]
        got = pp.choose(u + u[:4], n, 10, mock)
        self.assertEqual(Counter(r["family"] for r in got), {"shortest_route": 10, "aiw": 5})
        self.assertEqual(got, pp.choose(u + u[:4], n, 10, mock))
        self.assertEqual(len({same_text(r["question"]) for r in got}), 15)
        self.assertNotIn("Route 3?", " ".join(r["question"] for r in pp.choose(u, n, 30, mock)))


class SavedPool(unittest.TestCase):
    def test_every_puzzle_is_usable(self):
        with open(POOL, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        with open(os.path.join(helpers.ROOT, "data", "train", "pool.jsonl"), encoding="utf-8") as f:
            old = [json.loads(line) for line in f]
        with open(os.path.join(helpers.ROOT, "data", "mock", "mock_test.jsonl"), encoding="utf-8") as f:
            mock = {same_text(json.loads(line)["question"]) for line in f}
        self.assertGreater(len(rows), 1500)
        self.assertFalse({r["family"] for r in rows} & (set(TEST_ONLY_FAMILIES) | {r["family"] for r in old}))
        self.assertEqual(len({r["id"] for r in rows + old}), len(rows + old))
        questions = [same_text(r["question"]) for r in rows + old]
        self.assertEqual(len(set(questions)), len(questions))
        self.assertFalse(mock & set(questions))
        for r in rows:
            self.assertTrue(normalize_answer(r["answer"], r["answer_type"]), r)
            self.assertTrue(r["question"].endswith(ANSWER_FORMAT_HINT[r["answer_type"]]), r)
            self.assertNotRegex(r["question"], r"(?i)with the .* only\.|(respond|reply|provide|return) only|[^.?:!] Answer with just")


if __name__ == "__main__":
    unittest.main()
