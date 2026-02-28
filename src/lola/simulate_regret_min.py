from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .bandits import (
    simulate_explore_and_commit,
    simulate_lola_2ucb,
    simulate_pure_llm_greedy,
    simulate_ucb,
)
from .metrics import PairedTTestResult, paired_ttest, p_to_stars
from .utils import ensure_dir, set_global_seed


ALGO_ORDER = [
    "LOLA",  # LLM-2UCBs (min(U1,U2))
    "UCB_with_LLM_priors",  # argmax U2 only
    "UCB",  # regular UCB
    "Pure_LLM",  # greedy by predicted CTR
    "E_C",  # Explore & Commit
]


def load_test_with_predictions(test_csv: str | Path, pred_csv: str | Path) -> pd.DataFrame:
    test_df = pd.read_csv(test_csv)
    pred_df = pd.read_csv(pred_csv)

    # Normalize columns
    if "real_CTR" in pred_df.columns:
        pred_df = pred_df.rename(columns={"real_CTR": "CTR"})
    if "pred_CTR" not in pred_df.columns:
        raise ValueError("pred_csv must contain column pred_CTR (from scripts/01_finetune_ctr_lora.py output).")

    merged = pd.merge(
        test_df,
        pred_df[["test_id", "headline", "pred_CTR"]],
        on=["test_id", "headline"],
        how="left",
        validate="one_to_one",
    )
    if merged["pred_CTR"].isna().any():
        missing = int(merged["pred_CTR"].isna().sum())
        raise ValueError(
            f"After merge, {missing} rows have missing pred_CTR. "
            "Ensure pred_csv corresponds to the same test split."
        )
    return merged


def _seed_for(seed: int, test_id: int, tau: int, algo: str) -> int:
    # Stable per-(test, tau, algo) seed
    # Use a simple hashing approach
    h = (seed * 1000003) ^ (test_id * 9176) ^ (tau * 131) ^ (hash(algo) & 0xFFFFFFFF)
    return int(h & 0xFFFFFFFF)


def simulate_one_test_one_tau(
    p_true: np.ndarray,
    mu_aux: np.ndarray,
    tau: int,
    alpha: float,
    n_aux: int,
    explore_frac: float,
    seed: int,
    test_id: int,
    clip_pred: bool = True,
) -> Dict[str, float]:
    K = len(p_true)
    T = int(tau * K)

    if clip_pred:
        mu_aux = np.clip(mu_aux, 0.0, 1.0)

    results: Dict[str, float] = {}

    # LOLA
    rng = np.random.default_rng(_seed_for(seed, test_id, tau, "LOLA"))
    res = simulate_lola_2ucb(p_true, mu_aux, T=T, alpha=alpha, n_aux=n_aux, rng=rng, use_min_two_ucbs=True)
    results["LOLA"] = res.total_clicks / tau

    # UCB with LLM priors (argmax U2 only)
    rng = np.random.default_rng(_seed_for(seed, test_id, tau, "UCB_with_LLM_priors"))
    res = simulate_lola_2ucb(p_true, mu_aux, T=T, alpha=alpha, n_aux=n_aux, rng=rng, use_min_two_ucbs=False)
    results["UCB_with_LLM_priors"] = res.total_clicks / tau

    # Standard UCB
    rng = np.random.default_rng(_seed_for(seed, test_id, tau, "UCB"))
    res = simulate_ucb(p_true, T=T, alpha=alpha, rng=rng)
    results["UCB"] = res.total_clicks / tau

    # Pure LLM greedy
    rng = np.random.default_rng(_seed_for(seed, test_id, tau, "Pure_LLM"))
    res = simulate_pure_llm_greedy(p_true, mu_aux, T=T, rng=rng)
    results["Pure_LLM"] = res.total_clicks / tau

    # Explore & Commit
    rng = np.random.default_rng(_seed_for(seed, test_id, tau, "E_C"))
    res = simulate_explore_and_commit(p_true, T=T, explore_frac=explore_frac, rng=rng)
    results["E_C"] = res.total_clicks / tau

    return results


def run_simulation(
    df: pd.DataFrame,
    taus: List[int],
    alpha: float = 0.08,
    n_aux: int = 1000,
    explore_frac: float = 0.2,
    seed: int = 123,
    clip_pred: bool = True,
    n_tests_max: int | None = None,
) -> pd.DataFrame:
    """
    Return a long dataframe with columns:
        test_id, tau, LOLA, UCB_with_LLM_priors, UCB, Pure_LLM, E_C
    where each algorithm value is (total_clicks / tau) for that test.
    """
    test_ids = sorted(df["test_id"].unique().tolist())
    if n_tests_max is not None:
        test_ids = test_ids[: int(n_tests_max)]

    rows = []
    for tid in test_ids:
        g = df[df["test_id"] == tid].copy()
        # True CTR from data
        p_true = g["CTR"].to_numpy(dtype=float)
        # LLM-predicted CTR
        mu_aux = g["pred_CTR"].to_numpy(dtype=float)

        for tau in taus:
            out = simulate_one_test_one_tau(
                p_true=p_true,
                mu_aux=mu_aux,
                tau=tau,
                alpha=alpha,
                n_aux=n_aux,
                explore_frac=explore_frac,
                seed=seed,
                test_id=int(tid),
                clip_pred=clip_pred,
            )
            row = {"test_id": int(tid), "tau": int(tau)}
            row.update(out)
            rows.append(row)

    return pd.DataFrame(rows)


def summarize_for_figure(df_long: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean across tests for each tau and algorithm, for Figure 5.
    """
    summary = (
        df_long.groupby("tau")[ALGO_ORDER]
        .mean()
        .reset_index()
        .sort_values("tau")
        .reset_index(drop=True)
    )
    return summary


def make_table7(df_long: pd.DataFrame) -> pd.DataFrame:
    """
    Replicate Table 7 style comparisons:
    - Percent improvement: 100*(mean_A/mean_B - 1)
    - Paired t-test p-values over per-test y-values
    """
    out_rows = []
    for tau, g in df_long.groupby("tau"):
        tau = int(tau)
        # per-test arrays
        lola = g["LOLA"].to_numpy()
        ucb_llm = g["UCB_with_LLM_priors"].to_numpy()
        ucb = g["UCB"].to_numpy()
        pure = g["Pure_LLM"].to_numpy()
        ec = g["E_C"].to_numpy()

        # means for percent improvement
        mean = {
            "LOLA": float(np.mean(lola)),
            "UCB_with_LLM_priors": float(np.mean(ucb_llm)),
            "UCB": float(np.mean(ucb)),
            "Pure_LLM": float(np.mean(pure)),
            "E_C": float(np.mean(ec)),
        }

        def pct(a: str, b: str) -> float:
            return 100.0 * (mean[a] / mean[b] - 1.0)

        def test(a_arr: np.ndarray, b_arr: np.ndarray) -> PairedTTestResult:
            return paired_ttest(a_arr, b_arr)

        res = {
            "tau": tau,
            "LOLA_vs_UCB_with_LLM_priors": pct("LOLA", "UCB_with_LLM_priors"),
            "LOLA_vs_UCB": pct("LOLA", "UCB"),
            "LOLA_vs_Pure_LLM": pct("LOLA", "Pure_LLM"),
            "LOLA_vs_E_C": pct("LOLA", "E_C"),
            "UCB_vs_Pure_LLM": pct("UCB", "Pure_LLM"),
            "UCB_vs_E_C": pct("UCB", "E_C"),
            "Pure_LLM_vs_E_C": pct("Pure_LLM", "E_C"),
        }

        # p-values (paired t-tests on per-test y)
        pv = {
            "LOLA_vs_UCB_with_LLM_priors_p": test(lola, ucb_llm).p_value,
            "LOLA_vs_UCB_p": test(lola, ucb).p_value,
            "LOLA_vs_Pure_LLM_p": test(lola, pure).p_value,
            "LOLA_vs_E_C_p": test(lola, ec).p_value,
            "UCB_vs_Pure_LLM_p": test(ucb, pure).p_value,
            "UCB_vs_E_C_p": test(ucb, ec).p_value,
            "Pure_LLM_vs_E_C_p": test(pure, ec).p_value,
        }
        # stars
        stars = {k.replace("_p", "_stars"): p_to_stars(v) for k, v in pv.items()}
        res.update(pv)
        res.update(stars)

        out_rows.append(res)

    return pd.DataFrame(out_rows).sort_values("tau").reset_index(drop=True)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--test_csv", type=str, required=True)
    p.add_argument("--pred_csv", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--clip_pred", action="store_true", help="Clip predicted CTR into [0,1] before using as prior.")
    p.add_argument("--no_clip_pred", dest="clip_pred", action="store_false")
    p.set_defaults(clip_pred=True)

    p.add_argument("--alpha", type=float, default=0.08)
    p.add_argument("--n_aux", type=int, default=1000)
    p.add_argument("--explore_frac", type=float, default=0.2)

    p.add_argument(
        "--taus",
        type=int,
        nargs="+",
        default=[50, 100, 200, 400, 600, 800, 1000],
    )
    p.add_argument("--n_tests_max", type=int, default=None, help="Debug: simulate only first N tests.")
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

    df_long.to_csv(out_dir / "sim_results_long.csv", index=False)

    summary = summarize_for_figure(df_long)
    summary.to_csv(out_dir / "figure5_summary.csv", index=False)

    table7 = make_table7(df_long)
    table7.to_csv(out_dir / "table7_relative_improvement.csv", index=False)


if __name__ == "__main__":
    main()
