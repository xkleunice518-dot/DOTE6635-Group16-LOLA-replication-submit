from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_finetune_curves(log_pkl: str | Path, out_pdf: str | Path) -> None:
    with open(log_pkl, "rb") as f:
        log = pickle.load(f)

    epoch = log["epoch_rec"]
    train_loss = log["train_loss_rec"]
    test_loss = log["test_loss_rec"]
    train_acc = log["train_accuracy_rec"]
    test_acc = log["test_accuracy_rec_all"]

    fig = plt.figure(figsize=(8, 6))
    ax1 = fig.add_subplot(2, 1, 1)
    ax1.plot(epoch, train_loss, label="Training Loss")
    ax1.plot(epoch, test_loss, label="Test Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mean Squared Error")
    ax1.legend()

    ax2 = fig.add_subplot(2, 1, 2)
    ax2.plot(epoch, [100 * x for x in train_acc], label="Training Accuracy")
    ax2.plot(epoch, [100 * x for x in test_acc], label="Test Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()

    fig.tight_layout()
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def plot_figure5(summary_csv: str | Path, out_pdf: str | Path) -> None:
    df = pd.read_csv(summary_csv)
    x = df["tau"].to_numpy()

    fig = plt.figure(figsize=(7.5, 4.5))
    ax = fig.add_subplot(1, 1, 1)

    # Match paper legend ordering roughly
    ax.plot(x, df["LOLA"], marker="o", label="LLM-2UCBs (LOLA)")
    ax.plot(x, df["UCB_with_LLM_priors"], marker="o", label="UCB with LLM priors")
    ax.plot(x, df["UCB"], marker="o", label="UCB")
    ax.plot(x, df["Pure_LLM"], marker="o", label="Pure LLM")
    ax.plot(x, df["E_C"], marker="o", label="E&C")

    ax.set_xlabel("Traffic/Impressions per headline in tests τ")
    ax.set_ylabel("Average clicks per test per period")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["figure4", "figure5"], required=True)
    p.add_argument("--log_pkl", type=str, default=None)
    p.add_argument("--summary_csv", type=str, default=None)
    p.add_argument("--out_pdf", type=str, required=True)
    return p


def main():
    args = build_argparser().parse_args()
    if args.mode == "figure4":
        if args.log_pkl is None:
            raise ValueError("--log_pkl is required for figure4")
        plot_finetune_curves(args.log_pkl, args.out_pdf)
    else:
        if args.summary_csv is None:
            raise ValueError("--summary_csv is required for figure5")
        plot_figure5(args.summary_csv, args.out_pdf)


if __name__ == "__main__":
    main()
