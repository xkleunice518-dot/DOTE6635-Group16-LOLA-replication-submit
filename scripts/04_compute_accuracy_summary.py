#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path as _Path
sys.path.append(str((_Path(__file__).resolve().parents[1] / 'src').resolve()))


import argparse
import pandas as pd

from lola.metrics import random_guess_accuracy, winner_accuracy_from_long_df


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--test_csv", type=str, required=True, help="Processed test.csv")
    p.add_argument("--pred_csv", type=str, required=True, help="predictions_test.csv from finetune step")
    return p


def main():
    args = build_argparser().parse_args()
    test_df = pd.read_csv(args.test_csv)
    pred_df = pd.read_csv(args.pred_csv)

    # Random guess
    rg = random_guess_accuracy(test_df)

    # LoRA accuracy
    if "real_CTR" in pred_df.columns:
        pred_df = pred_df.rename(columns={"real_CTR": "CTR"})
    df_long = pred_df[["test_id", "headline", "CTR", "pred_CTR"]].rename(columns={"CTR": "real_CTR"})
    acc = winner_accuracy_from_long_df(df_long, true_col="real_CTR", pred_col="pred_CTR")

    print(f"Random guess accuracy: {100*rg:.2f}%")
    print(f"LoRA(Llama3) winner accuracy: {100*acc:.2f}%")


if __name__ == "__main__":
    main()
