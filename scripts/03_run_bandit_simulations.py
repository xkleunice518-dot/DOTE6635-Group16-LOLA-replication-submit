#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path as _Path
sys.path.append(str((_Path(__file__).resolve().parents[1] / 'src').resolve()))


import argparse
from pathlib import Path

from lola.simulate_regret_min import load_test_with_predictions, run_simulation, summarize_for_figure, make_table7
from lola.plots import plot_figure5
from lola.utils import ensure_dir, set_global_seed


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--test_csv", type=str, required=True)
    p.add_argument("--pred_csv", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--alpha", type=float, default=0.08)
    p.add_argument("--n_aux", type=int, default=1000)
    p.add_argument("--explore_frac", type=float, default=0.2)
    p.add_argument("--taus", type=int, nargs="+", default=[50, 100, 200, 400, 600, 800, 1000])
    p.add_argument("--clip_pred", action="store_true")
    p.add_argument("--no_clip_pred", dest="clip_pred", action="store_false")
    p.set_defaults(clip_pred=True)
    p.add_argument("--n_tests_max", type=int, default=None)
    return p


def main():
    args = build_argparser().parse_args()
    set_global_seed(args.seed)
    out_dir = ensure_dir(args.out_dir)

    df = load_test_with_predictions(args.test_csv, args.pred_csv)

    df_long = run_simulation(
        df=df,
        taus=args.taus,
        alpha=args.alpha,
        n_aux=args.n_aux,
        explore_frac=args.explore_frac,
        seed=args.seed,
        clip_pred=args.clip_pred,
        n_tests_max=args.n_tests_max,
    )
    df_long.to_csv(Path(out_dir) / "sim_results_long.csv", index=False)

    summary = summarize_for_figure(df_long)
    summary_path = Path(out_dir) / "figure5_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Plot Figure 5
    fig5_path = Path(out_dir) / "figure5_avg_clicks.pdf"
    plot_figure5(summary_path, fig5_path)

    # Table 7
    table7 = make_table7(df_long)
    table7_path = Path(out_dir) / "table7_relative_improvement.csv"
    table7.to_csv(table7_path, index=False)

    print(f"[03_run_bandit_simulations] Saved: {fig5_path}")
    print(f"[03_run_bandit_simulations] Saved: {table7_path}")
    print(f"[03_run_bandit_simulations] Saved: {Path(out_dir) / 'sim_results_long.csv'}")


if __name__ == "__main__":
    main()
