#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path as _Path
sys.path.append(str((_Path(__file__).resolve().parents[1] / 'src').resolve()))


import argparse
from pathlib import Path

from lola.data_processing import load_raw_upworthy, preprocess_to_ctr_all, save_split_result, split_train_calibrate_test, summarize_dataset
from lola.utils import set_global_seed


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--raw_dir", type=str, required=True, help="Directory containing 3 Upworthy CSVs")
    p.add_argument("--out_dir", type=str, required=True, help="Output directory for processed data")
    p.add_argument("--seed", type=int, default=42)
    return p


def main():
    args = build_argparser().parse_args()
    set_global_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[00_prepare_data] Loading raw CSVs from: {args.raw_dir}")
    df_raw = load_raw_upworthy(args.raw_dir)

    print(f"[00_prepare_data] Raw rows: {len(df_raw):,}")
    ctr_all = preprocess_to_ctr_all(df_raw)

    summary = summarize_dataset(ctr_all)
    print("[00_prepare_data] After headline-test filtering:")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  - {k}: {v:.6f}")
        else:
            print(f"  - {k}: {v:,}")

    split = split_train_calibrate_test(ctr_all, seed=args.seed)
    save_split_result(split, out_dir)

    print(f"[00_prepare_data] Saved outputs to: {out_dir}")
    print("  - ctr-all.csv")
    print("  - train.csv / calibrate.csv / test.csv")
    print("  - code_dataset/LoRA_CTR_train.csv / LoRA_CTR_calibrate.csv / LoRA_CTR_test.csv")


if __name__ == "__main__":
    main()
