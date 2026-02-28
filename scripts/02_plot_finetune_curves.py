#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path as _Path
sys.path.append(str((_Path(__file__).resolve().parents[1] / 'src').resolve()))


import argparse

from lola.plots import plot_finetune_curves


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--log_pkl", type=str, required=True)
    p.add_argument("--out_pdf", type=str, required=True)
    return p


def main():
    args = build_argparser().parse_args()
    plot_finetune_curves(args.log_pkl, args.out_pdf)


if __name__ == "__main__":
    main()
