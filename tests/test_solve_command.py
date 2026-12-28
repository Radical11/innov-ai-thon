"""Runs the exact competition command, with tests/fake_vllm standing in for the model."""
import helpers
import json
import os
import subprocess
import sys
import tempfile
import unittest

import solve
from test_solve import fake_weights


class Command(unittest.TestCase):
    def run_solve(self, d, n=300, adapter=False, versions=(), **env):
        fake_weights(f"{d}/weights/base/model.safetensors", {"w": [10, 10]}, {"tie_word_embeddings": True})
        if adapter:
            fake_weights(f"{d}/weights/adapter/adapter_model.safetensors", {"lora_A": [2, 8]})
            with open(f"{d}/weights/adapter/adapter_config.json", "w") as f:
                json.dump({"r": 16}, f)
        for v in versions:
            fake_weights(f"{d}/weights/adapters/{v}/adapter_model.safetensors", {"lora_A": [2, 8]})
            with open(f"{d}/weights/adapters/{v}/adapter_config.json", "w") as f:
                json.dump({"r": 16}, f)
        with open(f"{d}/in.jsonl", "w") as f:
            f.writelines(json.dumps({"id": f"p{i}", "question": "split" if i == 0 else f"q{i}"}) + "\n" for i in range(n))
        env = {**os.environ, "PYTHONPATH": os.path.join(helpers.ROOT, "tests", "fake_vllm"), **env}
        run = subprocess.run([sys.executable, os.path.join(helpers.ROOT, "solve.py"), "--input", f"{d}/in.jsonl", "--output-dir", f"{d}/out",
                              "--weights-dir", f"{d}/weights"], capture_output=True, text=True, env=env)
        check = subprocess.run([sys.executable, os.path.join(helpers.ROOT, "kit", "validate.py"), f"{d}/out/predictions.csv", f"{d}/in.jsonl",
                                f"{d}/out/generations.jsonl"], capture_output=True, text=True)
        self.assertEqual(check.returncode, 0, check.stdout + run.stderr)
        with open(f"{d}/out/run_info.json") as f:
            return run, json.load(f)

    def test_full_run_with_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            run, info = self.run_solve(d, adapter=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual((info["n_params"], info["n_answered"]), (116, 300))
        self.assertEqual(sorted(info["weight_sha256"]), ["adapter/adapter_model.safetensors", "base/model.safetensors"])
        self.assertEqual(info["mean_samples"], round((299 * 4 + 16) / 300, 2))

    def test_three_versions_take_turns_and_all_count_as_parameters(self):
        with tempfile.TemporaryDirectory() as d:
            run, info = self.run_solve(d, n=3, versions=("1_a", "2_b", "3_c"), FAKE_SHOW_VERSION="1")
            self.assertEqual(run.returncode, 0, run.stderr)
            with open(f"{d}/out/generations.jsonl") as f:
                tries = [json.loads(x) for x in f]
        first = [t["text"] for t in tries if t["id"] == "p0"]
        self.assertEqual(first[:7], [f"{v} seed {solve.SEED + i}\nANSWER: {i}" for i, v in enumerate(["1_a", "2_b", "3_c"] * 2 + ["1_a"])])
        self.assertEqual(info["n_params"], 100 + 3 * 16)
        self.assertEqual(len(info["weight_sha256"]), 4)
        self.assertEqual(info["settings"]["versions"], ["1_a", "2_b", "3_c"])

    def test_crash_partway_still_leaves_a_valid_submission(self):
        with tempfile.TemporaryDirectory() as d:
            run, info = self.run_solve(d, FAKE_CRASH_AFTER="1")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(info["n_answered"], 150)  # the first of two even batches
        self.assertIn("fake GPU crash", info["error"])
        self.assertIn("base/model.safetensors", info["weight_sha256"])

    def test_crash_before_any_answer_fails_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            run, info = self.run_solve(d, n=3, FAKE_CRASH_AFTER="0")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("base/model.safetensors", info["weight_sha256"])


if __name__ == "__main__":
    unittest.main()
