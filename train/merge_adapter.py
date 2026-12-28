"""Merge a LoRA adapter into its base model, so answering is faster and the submission is one plain model.

  python train/merge_adapter.py --base weights/base --adapter weights/round2_taught/adapter --out merged/base

Given several adapters, it merges their average: one model of the same size that blends all of them.

Merges in float32 and saves float16, which is what solve.py runs. Then it reloads the saved model and compares its next-token
scores with base + adapter; it stops with an error if they differ by more than rounding would explain.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

SKIP = ("*.safetensors", "*.index.json", "config.json", "*.bin", ".cache")  # everything else (tokenizer, licence) is copied as it is


def scores(model, ids):
    with torch.no_grad():
        return torch.log_softmax(model(input_ids=ids).logits[0].float(), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).eval()
    ids = torch.randint(0, base.config.vocab_size, (1, 64), generator=torch.Generator().manual_seed(0))
    plain = scores(base, ids)
    names = [f"a{i}" for i in range(len(args.adapter))]
    model = PeftModel.from_pretrained(base, args.adapter[0], adapter_name=names[0])
    for name, path in zip(names[1:], args.adapter[1:]):
        model.load_adapter(path, adapter_name=name)
    if len(names) > 1:  # "cat" keeps the average of their changes exact
        model.add_weighted_adapter(names, [1 / len(names)] * len(names), "average", combination_type="cat")
        model.set_adapter("average")
    model.eval()
    want = scores(model, ids)
    merged = model.merge_and_unload().to(torch.float16)
    merged.save_pretrained(args.out)
    skipped = {p for s in SKIP for p in glob.glob(os.path.join(args.base, s))}
    for path in glob.glob(os.path.join(args.base, "*")):
        if path not in skipped and os.path.isfile(path):
            shutil.copy(path, args.out)
    del base, model, merged

    got = scores(AutoModelForCausalLM.from_pretrained(args.out, dtype=torch.float32).eval(), ids)
    gap, effect = (got.exp() - want.exp()).abs().sum(-1).mean().item(), (plain.exp() - want.exp()).abs().sum(-1).mean().item()
    print(f"merged model against base + adapter: {gap:.5f} apart; the adapter itself moves the scores by {effect:.5f}")
    assert effect > 0, "the adapter changes nothing"
    assert gap < 0.2 * effect, "the merged model does not match base + adapter"
    print(f"merge ok: {args.out}")


if __name__ == "__main__":
    main()
