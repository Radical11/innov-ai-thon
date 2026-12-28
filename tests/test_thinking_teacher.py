"""Round 4: choosing tough puzzles, asking the thinking tutor, and keeping only its short right write-ups."""
import helpers
import io
import json
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(helpers.ROOT, "train"))
import thinking_teacher as tt  # noqa: E402


def row(i, family="arith", level=3, kind="integer", answer="5"):
    return {"id": i, "family": family, "difficulty": level, "answer_type": kind, "question": f"question {i}?", "answer": answer, "source": "s"}


def try_(i="a", text="Two and three make five.\nANSWER: 5", n=100, finished=True):
    return {"id": i, "text": text, "n_tokens": n, "thinking_tokens": 900, "finished_thinking": finished}


words = lambda text: len(text.split())  # noqa: E731


class Pool(unittest.TestCase):
    def test_unsolved_and_new_level_3_puzzles_only(self):
        tried = [row("old1"), row("old2")] + [row(f"z{i}", "zebra") for i in range(100)]
        kit = [row("old1"), row("k1"), row("easy", level=1), row("mocked"), row("trained")]
        pool = tt.tough_puzzles(tried, {"old1"}, kit, [row("trained")], [row("mocked")])
        ids = [r["id"] for r in pool if not r["id"].startswith(("z", "new"))]
        self.assertEqual(sorted(ids), ["k1", "old2"])
        self.assertEqual(sum(r["family"] == "zebra" for r in pool), tt.PER_UNSOLVED_TYPE)
        self.assertEqual({r["difficulty"] for r in pool}, {3})
        self.assertEqual(len({r["id"] for r in pool}), len(pool))


class Usable(unittest.TestCase):
    def test_keeps_a_right_write_up_and_cuts_after_the_answer(self):
        self.assertEqual(tt.usable(row("a"), try_(text="Work.\nANSWER: 5\n\nHope it helps"), words), "Work.\nANSWER: 5")

    def test_drops_wrong_long_unfinished_and_bare_answers(self):
        for bad in (try_(text="Work.\nANSWER: 6"), try_(n=tt.WRITE_TOKENS), try_(n=5), try_(text="<think> hm </think>\nANSWER: 5"),
                    try_(text="word " * tt.LONGEST + "\nANSWER: 5")):
            self.assertIsNone(tt.usable(row("a"), bad, words))

    def test_a_guessable_answer_needs_finished_thinking(self):
        r = row("a", kind="name", answer="Asha")
        self.assertIsNone(tt.usable(r, try_(text="Work.\nANSWER: Asha", finished=False), words))
        self.assertTrue(tt.usable(r, try_(text="Work.\nANSWER: Asha"), words))
        self.assertTrue(tt.usable(row("a"), try_(finished=False), words))

    def test_adds_one_write_up_per_puzzle_and_never_a_puzzle_already_there(self):
        base = [{**row("b"), "solution": "x"}]
        out = tt.add_writeups(base, [row("a"), row("b")], [try_("a"), try_("a"), try_("b")], words)
        self.assertEqual([r["id"] for r in out], ["b", "a"])
        self.assertIn("after thinking", out[1]["source"])


class Asking(unittest.TestCase):
    def test_stops_before_a_batch_that_would_run_late(self):
        now, asked, out = [0.0], [], io.StringIO()

        def answer(questions, seed):
            asked.append(len(questions))
            now[0] += 100
            return [("Work.\nANSWER: 5", 50, 10, True)] * len(questions)

        tt.ask_all([row(str(i)) for i in range(10)], answer, out, minutes=250 / 60, clock=lambda: now[0], chunk=2)
        self.assertEqual(asked, [2, 2])  # a third batch would end at 300 s, after the 250 s limit
        self.assertEqual([json.loads(x)["id"] for x in out.getvalue().splitlines()], ["0", "1", "2", "3"])

    def test_thinks_first_then_writes_from_its_thoughts(self):
        calls = []

        class Llm:
            def generate(self, prompts, params, use_tqdm):
                calls.append((prompts, params))
                text, why = (("\nhmm so 5\n", "stop") if params.get("stop") else ("Work.\nANSWER: 5", "stop"))
                return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text=text, token_ids=[1, 2, 3], finish_reason=why)]) for _ in prompts]

        class Tok:
            def apply_chat_template(self, msgs, **kw):
                assert kw["enable_thinking"]
                return msgs[1]["content"] + "|<think>"

            def __call__(self, text, **kw):
                return {"input_ids": text}

        with mock.patch.dict(sys.modules, vllm=types.SimpleNamespace(SamplingParams=lambda **kw: kw)):
            got = tt.think_then_write(types.SimpleNamespace(llm=Llm(), tok=Tok()), ["q1", "q2"], seed=1)
        self.assertEqual(got, [("Work.\nANSWER: 5", 3, 3, True)] * 2)
        self.assertEqual(calls[0][1]["max_tokens"], tt.THINK_TOKENS)
        self.assertEqual(calls[1][0][0]["prompt_token_ids"], "q1|<think>\nhmm so 5" + tt.CLOSE)
        self.assertLessEqual(calls[1][1]["max_tokens"], 1024)


if __name__ == "__main__":
    unittest.main()
