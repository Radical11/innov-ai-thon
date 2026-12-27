r"""The organisers' training script (kit/train_sft.py, same arguments) with a fixed random seed, so a run can be repeated.

  python train/train_lora.py --model weights/base --train data/train/train_own.jsonl --out runs/own --n 99999 --epochs 2 --lr 1e-4 \
         --micro-bs 2 --grad-accum 8     # still 16 examples per step; 8 or 4 at a time may not fit a T4 with our longest ones
"""
import os
import runpy

import transformers

if __name__ == "__main__":
    transformers.set_seed(0)
    runpy.run_path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kit", "train_sft.py"), run_name="__main__")
