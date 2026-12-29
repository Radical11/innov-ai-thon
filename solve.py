"""Answer every puzzle with our model: vLLM for speed, voting for accuracy.

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

weights/base/ holds the model; weights/adapter/ (optional) holds a LoRA adapter.
Writes predictions.csv, generations.jsonl and run_info.json to the output folder.

Voting: ask twice about every puzzle. Puzzles whose answers disagree get up to 8 tries, two at a time. Then, if
time is left, puzzles whose first 2 answers agreed are asked twice more, and undecided ones go on up to 16.
A puzzle is done when 4 answers all agree or the leading answer can't be caught. The puzzle text is only ever
passed to the model.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import platform
import random
import re
import struct
import time
import traceback
from collections import Counter

ROUND = 2                    # answers asked for per puzzle in each round
AGREE = 4                    # this many matching answers, with none different, settle a puzzle
FIRST_AGREE, FIRST_SAMPLES = 2, 8  # until undecided puzzles have 8 answers, 2 matching ones are enough to move on
MAX_SAMPLES = 16             # most answers for one puzzle
MAX_NEW_TOKENS = 1024        # competition limit for each answer
TIME_LIMIT_S = 105 * 60      # no new batch may run past this (the competition limit is 120 minutes)
CHUNK = 256                  # most puzzles per batch; the clock is checked between batches
MIN_BATCH = 32               # don't start a batch smaller than this just to fill the last minutes
CONTEXT = 8192               # longest puzzle + answer, in tokens
SEED = 2027
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}  # Qwen3's advice for non-thinking mode
PARAM_LIMIT = 2_000_000_000

# Must stay identical to kit/train_sft.py (tests/test_solve.py checks this).
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")


# ---------------------------------------------------------------- reading answers (same rule as the official scorer)
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text):
    found = ANSWER_RE.findall(text or "")
    ans = (found[-1].strip().splitlines() or [""])[0].strip() if found else ""  # "ANSWER: " and nothing after it is no answer
    nested = NESTED_RE.match(ans)
    while nested:
        ans = nested.group(1).strip()
        nested = NESTED_RE.match(ans)
    return ans[:64]


# ---------------------------------------------------------------- voting
def vote_key(answer):
    """Answers that differ only in formatting count as the same vote: '1,200' = '1200', 'North-East' = 'north east'."""
    s = answer.strip().strip("*`\"'").rstrip(".。,;:! *`\"'").casefold()
    if not s.strip("$\\[](){}|_ "):  # "$$" or "\\[": the model put its answer in a formula below, so this line holds none
        return ""
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    return re.sub(r"(?<=[a-z])[\s-]+(?=[a-z])", "", s)


def count_votes(answers):
    return Counter(k for k in map(vote_key, answers) if k)


def pick_answer(answers):
    votes = count_votes(answers)
    if not votes:
        return ""
    best = max(votes.values())  # on a tie, the answer that appeared first wins
    return next(a for a in answers if votes.get(vote_key(a)) == best)


def is_settled(answers, max_samples=MAX_SAMPLES, agree=AGREE):
    ranked = [n for _, n in count_votes(answers).most_common(2)] + [0, 0]
    if ranked[0] == len(answers) >= agree:
        return True
    return ranked[0] - ranked[1] > max_samples - len(answers)


def ask(sampler, questions, n, seed):
    """Like sampler.sample, but if one puzzle can't be run (say, too long for the model), only that one goes unanswered."""
    try:
        return sampler.sample(questions, n, seed)
    except Exception as e:
        if len(questions) == 1:
            print(f"skipped a puzzle: {e!r}"[:300], flush=True)
            return [[]]
        half = len(questions) // 2
        replies = ask(sampler, questions[:half], n, seed) + ask(sampler, questions[half:], n, seed)
        if not any(replies):  # nothing works any more, so the model itself is broken
            raise
        return replies


def vote_all(rows, sampler, clock=time.time, limit=TIME_LIMIT_S, chunk=CHUNK, min_batch=MIN_BATCH, save=None):
    """Returns ({id: answer}, {id: [(text, n_tokens), ...]}). `limit` is a time on `clock`."""
    gens, answers, slowest = {}, {}, 0.0  # slowest = seconds per puzzle in the slowest batch so far
    steps = [(asked, FIRST_AGREE) for asked in range(0, FIRST_SAMPLES, ROUND)] + [(asked, AGREE) for asked in range(ROUND, MAX_SAMPLES, ROUND)]
    for number, (asked, agree) in enumerate(steps, 1):
        todo = [r for r in rows if len(gens.get(r["id"], [])) == asked
                and not is_settled([extract_answer(t) for t, _ in gens.get(r["id"], [])], agree=agree)]
        size = math.ceil(len(todo) / max(1, math.ceil(len(todo) / chunk)))  # even batches, no tiny last one
        done = 0
        while done < len(todo):
            batch, began = todo[done:done + size], clock()
            fits = int((limit - began) / slowest) if slowest else len(batch)
            if fits < min(min_batch, len(batch)):
                print(f"TIME LIMIT: stopping in round {number}; {len(answers)}/{len(rows)} puzzles answered", flush=True)
                return answers, gens
            batch = batch[:fits]
            for r, replies in zip(batch, ask(sampler, [str(r.get("question") or "") for r in batch], ROUND, SEED + asked)):
                gens.setdefault(r["id"], []).extend(replies)
                answers[r["id"]] = pick_answer([extract_answer(t) for t, _ in gens[r["id"]]])
            done += len(batch)
            slowest = max(slowest, (clock() - began) / len(batch))
            if save:
                save(answers, gens)
            print(f"round {number}: {done}/{len(todo)} puzzles, {clock() - began:.0f}s", flush=True)
    return answers, gens


# ---------------------------------------------------------------- output files
def write_answers(out_dir, rows, answers, gens):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        w.writerows([r["id"], answers.get(r["id"], "")] for r in rows)
    with open(os.path.join(out_dir, "generations.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            for i, (text, n) in enumerate(gens.get(r["id"], [])):
                f.write(json.dumps({"id": r["id"], "sample": i, "n_tokens": n, "text": text}) + "\n")


def write_info(out_dir, info):
    with open(os.path.join(out_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)


# ---------------------------------------------------------------- weights
def tensor_sizes(path):
    """{tensor name: number of values}, read from a safetensors header without loading the file."""
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    sizes = {}
    for name, info in header.items():
        if name != "__metadata__":
            sizes[name] = 1
            for d in info["shape"]:
                sizes[name] *= d
    return sizes


def count_params(weights_dir):
    """Parameters under the 2.0B rule: base model + unmerged adapter, with a tied output layer counted once."""
    with open(os.path.join(weights_dir, "base", "config.json"), encoding="utf-8") as f:
        tied = json.load(f).get("tie_word_embeddings", False)
    sizes = {}
    for part in ("base", "adapter"):
        for path in glob.glob(os.path.join(weights_dir, part, "*.safetensors")):
            sizes.update({(part, k): n for k, n in tensor_sizes(path).items()})
    if tied:
        sizes.pop(("base", "lm_head.weight"), None)
    return sum(sizes.values())


def weight_hashes(weights_dir):
    out = {}
    for path in sorted(glob.glob(os.path.join(weights_dir, "**", "*"), recursive=True)):
        if path.endswith((".safetensors", ".bin", ".pt", ".gguf")):
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1 << 24), b""):
                    h.update(block)
            out[os.path.relpath(path, weights_dir).replace(os.sep, "/")] = h.hexdigest()
    return out


def lora_rank_limit(rank):
    return next(r for r in (8, 16, 32, 64, 128, 256, 320, 512) if r >= rank)  # the sizes vLLM accepts


# ---------------------------------------------------------------- the model
class VllmSampler:
    def __init__(self, weights_dir):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
        from vllm import LLM

        base, adapter = os.path.join(weights_dir, "base"), os.path.join(weights_dir, "adapter")
        extra, self.lora = {}, None
        if os.path.isdir(adapter):
            from vllm.lora.request import LoRARequest
            with open(os.path.join(adapter, "adapter_config.json"), encoding="utf-8") as f:
                extra = {"enable_lora": True, "max_lora_rank": lora_rank_limit(json.load(f)["r"])}
            self.lora = LoRARequest("adapter", 1, adapter)
        # float16 on every GPU: a Kaggle T4 has no bfloat16, and our test runs should match the final run
        self.llm = LLM(model=base, dtype="float16", max_model_len=CONTEXT, gpu_memory_utilization=0.9, seed=SEED, **extra)
        self.tok = self.llm.get_tokenizer()

    def prompt(self, question):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return {"prompt_token_ids": self.tok(text, add_special_tokens=False)["input_ids"]}

    def sample(self, questions, n, seed):
        from vllm import SamplingParams
        from vllm.sampling_params import RepetitionDetectionParams

        params = SamplingParams(n=n, seed=seed, max_tokens=MAX_NEW_TOKENS, **SAMPLING,
                                # stop an answer that keeps repeating itself: it won't finish, and tokens are the tie-breaker
                                repetition_detection=RepetitionDetectionParams(max_pattern_size=120, min_pattern_size=8, min_count=4))
        results = self.llm.generate([self.prompt(q) for q in questions], params, lora_request=self.lora, use_tqdm=False)
        return [[(o.text, len(o.token_ids)) for o in r.outputs] for r in results]


def main():
    started = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    args = ap.parse_args()

    with open(args.input, encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    write_answers(args.output_dir, rows, {}, {})
    n_params = count_params(args.weights_dir)
    print(f"{len(rows)} puzzles; {n_params:,} parameters (limit {PARAM_LIMIT:,})", flush=True)
    if n_params > PARAM_LIMIT:
        print("WARNING: OVER THE PARAMETER LIMIT. This submission would be disqualified.", flush=True)
    info = {"n_params": n_params, "weight_sha256": weight_hashes(args.weights_dir)}
    write_info(args.output_dir, info)

    sampler = VllmSampler(args.weights_dir)
    print(f"model ready after {time.time() - started:.0f}s", flush=True)
    answers, gens = {}, {}

    def save(latest_answers, latest_gens):
        nonlocal answers, gens
        answers, gens = latest_answers, latest_gens
        write_answers(args.output_dir, rows, answers, gens)

    try:
        # mixed order, so if time runs out the missing tries are spread over all kinds of puzzle
        vote_all(random.Random(SEED).sample(rows, len(rows)), sampler, limit=started + TIME_LIMIT_S, save=save)
    except Exception as e:  # a crash partway: keep the answers we have, and say so
        if not answers:
            raise
        traceback.print_exc()
        info["error"] = repr(e)
        print(f"ERROR: stopped early by {e!r}; keeping {len(answers)}/{len(rows)} answers", flush=True)

    import torch
    import transformers
    import vllm
    tokens = sum(n for replies in gens.values() for _, n in replies)
    info.update(n_puzzles=len(rows), n_answered=sum(map(bool, answers.values())),
                mean_generated_tokens=round(tokens / max(1, len(rows)), 1),
                mean_samples=round(sum(map(len, gens.values())) / max(1, len(rows)), 2),
                settings={"round": ROUND, "agree": AGREE, "first_agree": FIRST_AGREE, "first_samples": FIRST_SAMPLES, "max_samples": MAX_SAMPLES, "max_new_tokens": MAX_NEW_TOKENS, "seed": SEED, **SAMPLING},
                gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], python=platform.python_version(),
                torch=torch.__version__, transformers=transformers.__version__, vllm=vllm.__version__,
                wall_seconds=round(time.time() - started, 1))
    write_info(args.output_dir, info)
    print(f"answered {info['n_answered']}/{len(rows)}, {info['mean_samples']} samples and {info['mean_generated_tokens']} tokens "
          f"per puzzle, {info['wall_seconds']:.0f}s in total", flush=True)


if __name__ == "__main__":  # needed: vLLM starts helper processes that import this file
    main()
