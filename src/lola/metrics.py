from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, ttest_rel


def significance_test_one_news(
    impressions: List[float], clicks: List[float], CTRs: List[float], alpha: float = 0.05
) -> bool:
    """
    Replicate the authors' helper:

    Compare the headline with the highest CTR with each other headline using Fisher exact test.
    Return True if **all** those pairwise tests are significant (p < alpha).

    Source logic (from authors' repo):
    - find argmax CTR
    - for each other arm i:
        contingency = [[click_best, click_i],[nonclick_best, nonclick_i]]
        fisher_exact(contingency)
        if p < alpha continue else return False
    - return True
    """
    if len(impressions) != len(clicks) or len(clicks) != len(CTRs):
        raise ValueError("impressions/clicks/CTRs must have same length")
    if len(CTRs) < 2:
        return False

    best = int(np.argmax(CTRs))
    for i in range(len(CTRs)):
        if i == best:
            continue
        pair_clicks = [clicks[best], clicks[i]]
        pair_non_clicks = [
            impressions[best] - clicks[best],
            impressions[i] - clicks[i],
        ]
        contingency = [pair_clicks, pair_non_clicks]
        _, p = fisher_exact(contingency)
        if p < alpha:
            continue
        return False
    return True


def winner_accuracy_from_long_df(
    df: pd.DataFrame,
    test_id_col: str = "test_id",
    true_col: str = "real_CTR",
    pred_col: str = "pred_CTR",
) -> float:
    """
    Accuracy definition used in the paper: for each test, pick argmax predicted CTR,
    count if it matches argmax true CTR.
    """
    if df.empty:
        return float("nan")
    correct = []
    for tid, g in df.groupby(test_id_col):
        if g[true_col].isna().any() or g[pred_col].isna().any():
            continue
        true_idx = int(np.argmax(g[true_col].to_numpy()))
        pred_idx = int(np.argmax(g[pred_col].to_numpy()))
        correct.append(true_idx == pred_idx)
    if not correct:
        return float("nan")
    return float(np.mean(correct))


def random_guess_accuracy(test_df: pd.DataFrame, test_id_col: str = "test_id") -> float:
    """
    Expected accuracy of random guess:
        E[1/K] averaged over tests, where K is #arms in test.
    """
    ks = test_df.groupby(test_id_col)["headline"].nunique().to_numpy(dtype=float)
    return float(np.mean(1.0 / ks))


@dataclass
class PairedTTestResult:
    mean_diff: float
    t_stat: float
    p_value: float


def paired_ttest(a: np.ndarray, b: np.ndarray) -> PairedTTestResult:
    """
    Paired t-test over per-test metrics (e.g., clicks/τ), matching how Table 7 reports p-values.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must have same shape for paired t-test.")
    diff = a - b
    t_stat, p_value = ttest_rel(a, b, nan_policy="omit")
    return PairedTTestResult(mean_diff=float(np.nanmean(diff)), t_stat=float(t_stat), p_value=float(p_value))


def p_to_stars(p: float) -> str:
    if np.isnan(p):
        return ""
    if p <= 0.0001:
        return "****"
    if p <= 0.001:
        return "***"
    if p <= 0.01:
        return "**"
    if p <= 0.05:
        return "*"
    return ""
