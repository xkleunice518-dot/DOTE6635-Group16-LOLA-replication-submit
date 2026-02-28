#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path as _Path

# Ensure we import THIS repo's src/ first (avoid stale site-packages installs)
_SRC = (_Path(__file__).resolve().parents[1] / "src").resolve()
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import argparse

from lola.finetune_ctr import finetune_llama3_lora
from lola.utils import set_global_seed


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True, help="Local path to Meta-Llama-3-8B")
    p.add_argument("--data_dir", type=str, required=True, help="Processed data directory (contains train/test CSVs)")
    p.add_argument("--output_dir", type=str, required=True, help="Output directory")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--train_batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_fp16", action="store_true")
    p.add_argument("--use_4bit", action="store_true")
    return p


def main():
    args = build_argparser().parse_args()
    set_global_seed(args.seed)

    finetune_llama3_lora(
        model_path=args.model_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        weight_decay=args.weight_decay,
        grad_accum_steps=args.grad_accum_steps,
        seed=args.seed,
        fp16=not args.no_fp16,
        use_4bit=args.use_4bit,
    )


if __name__ == "__main__":
    main()
