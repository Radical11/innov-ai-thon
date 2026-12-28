"""Round 3's training file: the organisers' short solutions for the types that run out of space."""
import helpers
import os
import sys
import unittest
from collections import Counter

sys.path.insert(0, os.path.join(helpers.ROOT, "train"))
import short_solutions as ss  # noqa: E402
from check_training_data import find_problems  # noqa: E402


def row(i, family, level=2, solution="Short.\nANSWER: 5"):
    return {"id": i, "family": family, "difficulty": level, "answer_type": "integer", "question": f"question {i}?", "answer": "5",
            "solution": solution, "source": "x"}


KIT = [row(f"{f}{d}{i}", f, d) for f in ss.TYPES + ("blood",) for d in (1, 2, 3) for i in range(40)]


class ShortSolutions(unittest.TestCase):
    def test_only_the_three_types_change(self):
        before = [row("a", "coding"), row("b", "blood"), row("c", "machine-made")]
        after = ss.swap(before, KIT, per_type=20, mock=[])
        self.assertEqual([r["id"] for r in after if r["family"] not in ss.TYPES], ["b", "c"])
        self.assertNotIn("a", [r["id"] for r in after])
        self.assertEqual(Counter(r["family"] for r in after if r["family"] in ss.TYPES), {f: 20 for f in ss.TYPES})
        self.assertTrue(all("organisers' solution" in r["source"] for r in after if r["family"] in ss.TYPES))

    def test_other_types_can_be_chosen_and_the_rest_stay(self):
        before = [row("a", "coding"), row("b", "blood"), row("c", "seating")]
        after = ss.swap(before, KIT, per_type=20, mock=[], types=("blood", "scheduling"))
        self.assertEqual(Counter(r["family"] for r in after), {"coding": 1, "seating": 1, "blood": 20, "scheduling": 20})
        self.assertNotIn("b", [r["id"] for r in after])
        with self.assertRaises(ValueError):
            ss.swap(before, KIT, per_type=20, mock=[], types=("bloood",))

    def test_leaves_out_mock_puzzles_repeats_and_long_solutions(self):
        kit = KIT + [row("long", "coding", 3, "x" * (ss.MAX_CHARS + 1) + "\nANSWER: 5"), {**KIT[0], "id": "copy"}]
        mock = [{"question": r["question"].upper()} for r in KIT if r["id"].endswith("7")]
        after = ss.swap([], kit, per_type=60, mock=mock)
        self.assertFalse([r["id"] for r in after if r["id"].endswith("7") or r["id"] == "long"])
        self.assertEqual(find_problems(after, mock), [])

    def test_the_larger_file_contains_the_smaller_one(self):
        small, large = ({r["id"] for r in ss.swap([], KIT, n, [])} for n in (20, 60))
        self.assertLess(small, large)  # so the two versions differ only in how many there are


if __name__ == "__main__":
    unittest.main()
