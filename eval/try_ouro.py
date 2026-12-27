"""Side experiment: does the looped model Ouro-1.4B-Thinking beat Qwen3-1.7B on one try per puzzle?

  python eval/try_ouro.py --model path/to/Ouro-1.4B-Thinking --out runs/ouro
  python eval/try_ouro.py --model path/to/Ouro-1.4B-Thinking --out runs/ouro_think --think
  python eval/try_ouro.py --out runs/ouro --compare       # needs no GPU

Needs transformers 4.56.2 (4.54 and 4.55 clash with its code) and a GPU with 8 GB. Uses 40 mock-test puzzles (20 seen, 20 unseen), the same prompt and the
same 1,024-token limit as solve.py, and Ouro's own suggested sampling (temperature 1.0, top_p 0.7).
"""
import argparse
import gzip
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "eval"), os.path.join(ROOT, "kit")]
from build_mock_test import pick_evenly, read_jsonl  # noqa: E402
from evaluate import normalize_answer  # noqa: E402
from solve import MAX_NEW_TOKENS, SYSTEM, extract_answer  # noqa: E402

QWEN_LOG = os.path.join(ROOT, "logs", "mock_untouched_qwen3-1.7b.generations.jsonl.gz")


def pick_puzzles():
    rows = read_jsonl(os.path.join(ROOT, "data", "mock", "mock_test.jsonl"))
    picked = [r for s in ("seen", "unseen") for r in pick_evenly([r for r in rows if r["split"] == s], 20, random.Random(s))]
    return sorted(picked, key=lambda r: len(r["question"]))  # similar lengths together, so less padding


def run(model_dir, out, batch, minutes, think):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda").eval()
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    path = os.path.join(out, "generations.jsonl")
    done = {g["id"] for g in read_jsonl(path)} if os.path.exists(path) else set()
    todo, began = [r for r in pick_puzzles() if r["id"] not in done], time.time()
    torch.manual_seed(2027)
    for i in range(0, len(todo), batch):
        if time.time() - began > minutes * 60:
            print("out of time", flush=True)
            break
        rows, t0 = todo[i:i + batch], time.time()
        texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=think) for r in rows]
        x = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            y = model.generate(**x, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=1.0, top_p=0.7, top_k=0,
                               pad_token_id=tok.pad_token_id)
        secs = time.time() - t0
        with open(path, "a", encoding="utf-8") as f:
            for r, ids in zip(rows, y[:, x["input_ids"].shape[1]:].tolist()):
                n = ids.index(tok.eos_token_id) + 1 if tok.eos_token_id in ids else len(ids)
                text = tok.decode(ids[:n], skip_special_tokens=True)
                f.write(json.dumps({"id": r["id"], "sample": 0, "n_tokens": n, "text": text, "batch_seconds": round(secs, 1)}) + "\n")
                print(f"{r['id']} {r['family']}: {extract_answer(text)!r} (right: {r['answer']}), {n} tokens", flush=True)
        print(f"  {i + len(rows)}/{len(todo)}, {secs:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


def compare(out):
    puzzles = {r["id"]: r for r in pick_puzzles()}
    ouro = {g["id"]: g for g in read_jsonl(os.path.join(out, "generations.jsonl"))}
    with gzip.open(QWEN_LOG, "rt", encoding="utf-8") as f:
        qwen_all = [g for g in map(json.loads, f) if g["id"] in ouro]
    qwen = {g["id"]: g for g in qwen_all if g["sample"] == 0}

    def right(g):
        r = puzzles[g["id"]]
        return normalize_answer(extract_answer(g["text"]), r["answer_type"]) == normalize_answer(r["answer"], r["answer_type"])

    # Average within each puzzle first: puzzles Qwen found hard were tried more often and would count extra otherwise.
    for name, gens in (("Ouro-1.4B-Thinking", ouro.values()), ("Qwen3-1.7B, first try", qwen.values()),
                       ("Qwen3-1.7B, average try", qwen_all)):
        tries = {}
        for g in gens:
            tries.setdefault(g["id"], []).append((right(g), not extract_answer(g["text"]), g["n_tokens"]))
        mean = {i: [sum(c) / len(c) for c in zip(*t)] for i, t in tries.items()}
        by = {s: [m[0] for i, m in mean.items() if puzzles[i]["split"] == s] for s in ("seen", "unseen")}
        rate = "  ".join(f"{s} {sum(v):.1f}/{len(v)}" for s, v in by.items())
        print(f"{name:26s} {rate}  no answer {sum(m[1] for m in mean.values()) / len(mean):.0%}"
              f"  tokens {sum(m[2] for m in mean.values()) / len(mean):.0f}")
    both = [(right(ouro[i]), right(qwen[i])) for i in ouro]
    print("both right", both.count((True, True)), "| only Ouro", both.count((True, False)), "| only Qwen", both.count((False, True)),
          "| neither", both.count((False, False)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=60, help="start no new batch after this long")
    ap.add_argument("--think", action="store_true", help="make Ouro start with its thinking tag")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not a.compare:
        run(a.model, a.out, a.batch, a.minutes, a.think)
    compare(a.out)
