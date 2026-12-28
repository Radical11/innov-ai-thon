import helpers
import csv
import json
import os
import tempfile
import unittest
from collections import Counter
from unittest.mock import patch

import build_mock_test as bm
import check_training_data as ct
import score as sc

GOOD = {"id": "a", "family": "ranking", "difficulty": 1, "answer_type": "integer", "question": "Q one? Answer with just the integer.",
        "answer": "4", "solution": "2 + 2 = 4\nANSWER: 4", "source": "ours"}


def dev_rows():
    fams = ["arith", "blood", "calendar", "coding", "direction", "scheduling", "seating", "series"]
    return [{"id": f"{f}-{i}", "family": f, "difficulty": 1 + i % 3, "answer_type": "integer", "question": f"{f} {i}?",
             "answer": str(i), "solution": f"ANSWER: {i}"} for f in fams for i in range(40)]


class BuildMock(unittest.TestCase):
    def test_splits_have_the_planned_sizes_and_families(self):
        rows = bm.build(dev_rows(), harder=[])
        self.assertEqual(Counter(r["split"] for r in rows), {"seen": 200, "unseen": 200})
        self.assertEqual(set(Counter(r["family"] for r in rows if r["split"] == "seen").values()), {25})
        self.assertEqual({r["family"] for r in rows if r["split"] == "unseen"}, set(ct.TEST_ONLY_FAMILIES))

    def test_harder_puzzles_join_as_their_own_split(self):
        harder = [dict(r, id="h" + r["id"], question="hard " + r["question"]) for r in dev_rows()]
        rows = bm.build(dev_rows(), harder=harder)
        self.assertEqual(Counter(r["split"] for r in rows)["harder"], 200)

    def test_adding_harder_puzzles_does_not_change_the_other_puzzles(self):
        harder = [dict(r, question="hard " + r["question"]) for r in dev_rows()]
        keep = lambda rows: {(r["id"], r["question"]) for r in rows if r["split"] != "harder"}  # noqa: E731
        self.assertEqual(keep(bm.build(dev_rows(), [])), keep(bm.build(dev_rows(), harder)))

    def test_questions_and_ids_are_unique_and_ids_hide_the_family(self):
        rows = bm.build(dev_rows(), harder=[])
        self.assertEqual(len({r["question"] for r in rows}), len(rows))
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertFalse([r["id"] for r in rows if r["family"] in r["id"]])


class CheckTrainingData(unittest.TestCase):
    def check(self, *rows, mock=()):
        return " | ".join(ct.find_problems(list(rows), list(mock)))

    def test_good_row_passes(self):
        self.assertEqual(self.check(GOOD), "")

    def test_leak_from_mock_test_is_caught_despite_spacing_and_case(self):
        self.assertIn("mock test", self.check(GOOD, mock=[{"question": "q  ONE? answer with just the integer."}]))

    def test_test_only_family_is_caught(self):
        self.assertIn("test-only", self.check(dict(GOOD, family=ct.TEST_ONLY_FAMILIES[0])))

    def test_missing_field_is_caught(self):
        self.assertIn("source", self.check({k: v for k, v in GOOD.items() if k != "source"}))

    def test_duplicate_question_is_caught(self):
        self.assertIn("duplicate", self.check(GOOD, dict(GOOD, id="b")))

    def test_second_solution_to_the_same_puzzle_is_fine(self):
        self.assertEqual(self.check(GOOD, dict(GOOD, solution="Another way.\n" + GOOD["solution"])), "")

    def test_solution_ending_in_a_different_answer_is_caught(self):
        self.assertIn("solution", self.check(dict(GOOD, solution="ANSWER: 5")))


class Score(unittest.TestCase):
    def test_scores_run_logs_row_and_lists_wrong_answers(self):
        labels = [dict(GOOD, id="1", split="seen"), dict(GOOD, id="2", split="unseen", question="other")]
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "predictions.csv"), "w") as f:
                f.write("id,answer\n1,4\n2,9\n")
            with open(os.path.join(d, "generations.jsonl"), "w") as f:
                for i, n in (("1", 10), ("1", 20), ("2", 30)):
                    f.write(json.dumps({"id": i, "sample": 0, "n_tokens": n, "text": "ANSWER: 4"}) + "\n")
            row, wrong = sc.score_run(d, labels)
        self.assertEqual((row["seen"], row["unseen"], row["tokens_per_puzzle"]), (1.0, 0.0, 30.0))
        self.assertEqual(row["harder"], "")
        self.assertEqual([(w["id"], w["given"], w["answer"]) for w in wrong], [("2", "9", "4")])

    def test_main_creates_nested_report_and_appends_without_duplicate_header(self):
        labels = [dict(GOOD, id="1", split="seen")]
        with tempfile.TemporaryDirectory() as d:
            label_path = os.path.join(d, "labels.jsonl")
            with open(label_path, "w") as f:
                f.write(json.dumps(labels[0]) + "\n")
            with open(os.path.join(d, "predictions.csv"), "w") as f:
                f.write("id,answer\n1,4\n")
            with open(os.path.join(d, "generations.jsonl"), "w") as f:
                f.write(json.dumps({"id": "1", "sample": 0, "n_tokens": 10, "text": "ANSWER: 4"}) + "\n")
            report = os.path.join(d, "results", "nested", "results.csv")
            argv = ["score.py", d, "--name", "test run", "--labels", label_path, "--report", report]
            with patch("sys.argv", argv):
                sc.main()
                sc.main()
            with open(report, newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual([r["seen"] for r in rows], ["1.0", "1.0"])
            self.assertTrue(os.path.isfile(os.path.join(d, "wrong.jsonl")))


if __name__ == "__main__":
    unittest.main()
