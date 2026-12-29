import helpers
import csv
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest

import solve


class FakeSampler:
    """Stands in for the model: replies come from a script, and each puzzle takes a set number of seconds."""

    def __init__(self, script, seconds=1.0):
        self.script, self.seconds, self.now, self.calls = script, seconds, 0.0, []

    def clock(self):
        return self.now

    def sample(self, questions, n, seed):
        self.now += self.seconds * len(questions)
        self.calls.append((list(questions), n, seed))
        out = []
        for q in questions:
            replies = [self.script[q].pop(0) for _ in range(n)]
            out.append([(f"thinking\nANSWER: {r}" if r else "no idea", 7) for r in replies])
        return out


def rows(*qs):
    return [{"id": f"id-{q}", "question": q} for q in qs]


class Voting(unittest.TestCase):
    def test_four_matching_answers_stop_early(self):
        s = FakeSampler({"q": ["5"] * 16})
        answers, gens = solve.vote_all(rows("q"), s, clock=s.clock, limit=1e9)
        self.assertEqual((answers["id-q"], len(gens["id-q"])), ("5", 4))

    def test_disagreement_asks_up_to_sixteen_times_and_majority_wins(self):
        s = FakeSampler({"q": ["1", "2", "3", "2", "1", "3", "2", "4", "2", "1", "3", "2", "1", "4", "2", "5"]})
        answers, gens = solve.vote_all(rows("q"), s, clock=s.clock, limit=1e9)
        self.assertEqual((answers["id-q"], len(gens["id-q"])), ("2", 16))

    def test_stops_once_the_leader_cannot_be_caught(self):
        s = FakeSampler({"q": ["1", "2", "2", "2"] + ["2"] * 12})
        _, gens = solve.vote_all(rows("q"), s, clock=s.clock, limit=1e9)
        self.assertEqual(len(gens["id-q"]), 10)  # 9 to 1 with 6 left

    def test_formatting_differences_count_as_the_same_vote(self):
        self.assertTrue(solve.is_settled(["1,200", "1200", "**1200**", "1200."], 16))
        self.assertTrue(solve.is_settled(["North-East", "north east", "NORTH-EAST.", "North-East"], 16))

    def test_different_numbers_are_different_votes(self):
        self.assertFalse(solve.is_settled(["12", "1.2", "-12", "12"], 16))

    def test_missing_answers_never_win_or_settle(self):
        self.assertEqual(solve.pick_answer(["", "", "", "7"]), "7")
        self.assertFalse(solve.is_settled(["", "", "", ""], 16))
        self.assertEqual(solve.pick_answer(["", ""]), "")

    def test_every_round_uses_a_new_seed(self):
        s = FakeSampler({"q": [str(i) for i in range(16)]})
        solve.vote_all(rows("q"), s, clock=s.clock, limit=1e9)
        seeds = [seed + k for _, n, seed in s.calls for k in range(n)]
        self.assertEqual(len(seeds), len(set(seeds)))


class TimeLimit(unittest.TestCase):
    def test_every_puzzle_gets_a_first_answer_before_any_gets_more(self):
        s = FakeSampler({q: ["1", "2"] * 8 for q in "abcd"})
        solve.vote_all(rows(*"abcd"), s, clock=s.clock, limit=1e9, chunk=2)
        self.assertEqual([q for qs, _, _ in s.calls[:2] for q in qs], list("abcd"))

    def test_first_pass_asks_only_twice_so_everyone_gets_an_answer_early(self):
        s = FakeSampler({q: ["1", "2"] * 8 for q in "abcd"})
        solve.vote_all(rows(*"abcd"), s, clock=s.clock, limit=1e9, chunk=4)
        self.assertEqual(s.calls[0][1], 2)

    def test_last_batch_shrinks_to_use_the_time_left_without_overrunning(self):
        s = FakeSampler({q: ["1", "2"] * 8 for q in "abcd"}, seconds=50)
        answers, _ = solve.vote_all(rows(*"abcd"), s, clock=s.clock, limit=350, chunk=2, min_batch=1)
        self.assertEqual(s.now, 350)
        self.assertEqual(set(answers), {f"id-{q}" for q in "abcd"})

    def test_stops_rather_than_run_a_batch_too_small_to_be_worth_it(self):
        s = FakeSampler({q: ["1", "2"] * 8 for q in "abcd"}, seconds=50)
        solve.vote_all(rows(*"abcd"), s, clock=s.clock, limit=350, chunk=2, min_batch=2)
        self.assertEqual(s.now, 300)

    def test_undecided_puzzles_get_more_tries_before_agreeing_ones_are_double_checked(self):
        s = FakeSampler({"a": ["1"] * 16, "b": ["1", "2"] * 8})
        solve.vote_all(rows("a", "b"), s, clock=s.clock, limit=1e9)
        asked = ["".join(qs) for qs, _, _ in s.calls]
        self.assertEqual(asked[:4], ["ab", "b", "b", "b"])  # b reaches 8 tries first
        self.assertIn("a", asked[4])                        # then a gets its third and fourth try

    def test_batches_are_even_so_a_tiny_one_cannot_distort_the_time_estimate(self):
        s = FakeSampler({q: ["1"] * 16 for q in "abcde"})
        solve.vote_all(rows(*"abcde"), s, clock=s.clock, limit=1e9, chunk=4)
        self.assertEqual([len(qs) for qs, _, _ in s.calls[:2]], [3, 2])


class Outputs(unittest.TestCase):
    def test_official_validator_accepts_files_even_with_unanswered_puzzles(self):
        with tempfile.TemporaryDirectory() as d:
            rs = rows("a", "b")
            with open(os.path.join(d, "in.jsonl"), "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rs)
            solve.write_answers(d, rs, {"id-a": "x, y"}, {"id-a": [("ANSWER: x, y", 7)] * 4})
            r = subprocess.run([sys.executable, os.path.join(helpers.ROOT, "kit", "validate.py"), os.path.join(d, "predictions.csv"),
                                os.path.join(d, "in.jsonl"), os.path.join(d, "generations.jsonl")], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout)
            self.assertIn("mean 14.0", r.stdout)
            with open(os.path.join(d, "generations.jsonl")) as f:
                self.assertEqual([json.loads(x)["sample"] for x in f], [0, 1, 2, 3])

    def test_files_are_written_after_each_batch_so_a_crash_keeps_answers(self):
        class Crashing(FakeSampler):
            def sample(self, questions, n, seed):
                if self.calls:
                    raise RuntimeError("CUDA died")
                return super().sample(questions, n, seed)

        s, saved = Crashing({q: ["1"] * 16 for q in "abcd"}), []
        with self.assertRaises(RuntimeError):
            solve.vote_all(rows(*"abcd"), s, clock=s.clock, limit=1e9, chunk=2, save=lambda a, g: saved.append(dict(a)))
        self.assertEqual(saved, [{"id-a": "1", "id-b": "1"}])


def fake_weights(path, tensors, config=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = json.dumps({k: {"dtype": "F16", "shape": s, "data_offsets": [0, 0]} for k, s in tensors.items()}).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)) + header)
    if config is not None:
        with open(os.path.join(os.path.dirname(path), "config.json"), "w") as f:
            json.dump(config, f)


class Weights(unittest.TestCase):
    def test_tied_output_layer_counts_once_and_adapter_is_added(self):
        with tempfile.TemporaryDirectory() as d:
            fake_weights(f"{d}/base/model.safetensors", {"model.embed_tokens.weight": [100, 8], "lm_head.weight": [100, 8], "w": [5]},
                         {"tie_word_embeddings": True})
            self.assertEqual(solve.count_params(d), 805)
            fake_weights(f"{d}/adapter/adapter_model.safetensors", {"lora_A": [2, 8]})
            self.assertEqual(solve.count_params(d), 821)

    def test_untied_output_layer_is_counted(self):
        with tempfile.TemporaryDirectory() as d:
            fake_weights(f"{d}/base/model.safetensors", {"e": [100, 8], "lm_head.weight": [100, 8]}, {"tie_word_embeddings": False})
            self.assertEqual(solve.count_params(d), 1600)

    def test_adapter_rank_rounds_up_to_a_size_vllm_accepts(self):
        self.assertEqual([solve.lora_rank_limit(r) for r in (4, 16, 24, 64)], [8, 16, 32, 64])


class UnreadableVotes(unittest.TestCase):
    def test_leftover_math_symbols_never_outvote_an_answer(self):
        # the model often ends "Final Answer:", "$$", "\\boxed{8}", and the answer line then reads "$$"
        self.assertEqual(solve.pick_answer(["$$", "$$", "$$", "8"]), "8")
        self.assertEqual(solve.pick_answer(["\\[", "\\[", "Ravi"]), "Ravi")
        self.assertEqual(solve.pick_answer(["$$", "$$"]), "")

    def test_a_sign_can_be_an_answer(self):
        self.assertEqual(solve.pick_answer(["+", "+", "-"]), "+")


class MatchesKit(unittest.TestCase):
    """If these drift, training and inference use different prompts, or our answer differs from the scorer's."""

    def kit(self, name):
        with open(os.path.join(helpers.ROOT, "kit", name), encoding="utf-8") as f:
            return f.read()

    def test_system_prompt_is_the_one_used_in_training(self):
        found = re.search(r"^SYSTEM = (\(.+?\))$", self.kit("train_sft.py"), re.M | re.S)[1]
        self.assertEqual(solve.SYSTEM, eval(found))

    def test_answer_is_read_the_way_the_scorer_reads_it(self):
        for text, want in (("ANSWER: 4\nANSWER: 5 ", "5"), ("**ANSWER:** Ravi", "Ravi"), ("none", ""),
                           ("Final Answer: ANSWER: X", "X"), ("ANSWER: " + "x" * 90, "x" * 64)):
            self.assertEqual(solve.extract_answer(text).strip("* "), want)

    def test_an_answer_line_with_only_spaces_is_no_answer(self):
        # round 1 on Kaggle stopped on this: 2 of the model's 19,948 tries ended this way
        for text in ("So all three are liars.\n\n**ANSWER: ", "ANSWER:  \n", "**Answer:**  \nANSWER: "):
            self.assertEqual(solve.extract_answer(text), "")


if __name__ == "__main__":
    unittest.main()
