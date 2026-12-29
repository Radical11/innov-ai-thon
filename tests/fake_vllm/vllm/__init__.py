"""A stand-in for vLLM 0.32, so solve.py's real command can be tested without a GPU.

Argument names are copied from the vLLM 0.32.0 source; an unknown name fails here as it would there.
"""
import os
from types import SimpleNamespace

from .sampling_params import SamplingParams  # noqa: F401

__version__ = "fake"


class Tokenizer:
    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        assert [m["role"] for m in msgs] == ["system", "user"]
        return msgs[1]["content"]

    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [ord(c) for c in text]}


class LLM:
    def __init__(self, model, *, dtype="auto", seed=0, gpu_memory_utilization=0.92, max_model_len=None,
                 enable_lora=False, max_lora_rank=16):
        assert os.path.isfile(os.path.join(model, "config.json"))
        self.lora, self.calls, self.max_model_len = enable_lora, 0, max_model_len

    def get_tokenizer(self):
        return Tokenizer()

    def generate(self, prompts, sampling_params=None, *, use_tqdm=True, lora_request=None):
        self.calls += 1
        if self.calls > int(os.environ.get("FAKE_CRASH_AFTER", "999")):
            raise RuntimeError("fake GPU crash")
        assert bool(lora_request) == self.lora
        if any(len(p["prompt_token_ids"]) >= self.max_model_len for p in prompts):
            raise ValueError("The decoder prompt is longer than the maximum model length")
        out = []
        for p in prompts:
            question = "".join(map(chr, p["prompt_token_ids"]))
            # "split" puzzles get a different answer every time, so they need every round
            texts = [f"ANSWER: {i if 'split' in question else len(question)}" for i in range(sampling_params.n)]
            out.append(SimpleNamespace(outputs=[SimpleNamespace(text=t, token_ids=(1, 2, 3)) for t in texts]))
        return out
