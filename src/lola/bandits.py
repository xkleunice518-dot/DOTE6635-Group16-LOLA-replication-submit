from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def _argmax_random_tie(values: np.ndarray, rng: np.random.Generator) -> int:
    """Argmax with random tie-breaking."""
    max_val = np.max(values)
    idx = np.flatnonzero(values == max_val)
    if len(idx) == 1:
        return int(idx[0])
    return int(rng.choice(idx))


@dataclass
class BanditResult:
    total_clicks: int
    pulls: np.ndarray  # shape (K,)
    clicks: np.ndarray  # shape (K,)


def simulate_ucb(
    p_true: np.ndarray,
    T: int,
    alpha: float,
    rng: np.random.Generator,
) -> BanditResult:
    """
    Standard UCB used in the paper (Equation (2) / Section 4.1):
        U1_k = mu_hat_k + alpha * sqrt(log(t)/n_k)
    Initialization follows Algorithm 1: n_k starts at 1, c_k starts at 0, mu_hat starts at 0.
    """
    K = len(p_true)
    n = np.ones(K, dtype=np.int64)
    c = np.zeros(K, dtype=np.int64)
    mu = np.zeros(K, dtype=np.float64)

    total = 0
    for t in range(1, T + 1):
        logt = np.log(t)
        u = mu + alpha * np.sqrt(logt / n)
        a = _argmax_random_tie(u, rng)
        r = 1 if rng.random() < p_true[a] else 0
        total += r
        n[a] += 1
        c[a] += r
        mu[a] = c[a] / n[a]

    return BanditResult(total_clicks=int(total), pulls=n, clicks=c)


def simulate_lola_2ucb(
    p_true: np.ndarray,
    mu_aux: np.ndarray,
    T: int,
    alpha: float,
    n_aux: int,
    rng: np.random.Generator,
    use_min_two_ucbs: bool = True,
) -> BanditResult:
    """
    LOLA (LLM-2UCBs) from Algorithm 1:
        U1_k = mu_hat_k + alpha * sqrt(log(t)/n_k)
        U2_k = (c_k + mu_aux_k*n_aux)/(n_k + n_aux) + alpha * sqrt(log(t)/(n_k + n_aux))
        choose argmax_k min(U1_k, U2_k)

    If use_min_two_ucbs=False, we implement "UCB with LLM priors" that chooses argmax U2_k only.
    """
    K = len(p_true)
    n = np.ones(K, dtype=np.int64)
    c = np.zeros(K, dtype=np.int64)
    mu = np.zeros(K, dtype=np.float64)

    total = 0
    for t in range(1, T + 1):
        logt = np.log(t)
        u1 = mu + alpha * np.sqrt(logt / n)
        u2_mean = (c + mu_aux * n_aux) / (n + n_aux)
        u2 = u2_mean + alpha * np.sqrt(logt / (n + n_aux))
        if use_min_two_ucbs:
            u = np.minimum(u1, u2)
        else:
            u = u2
        a = _argmax_random_tie(u, rng)
        r = 1 if rng.random() < p_true[a] else 0
        total += r
        n[a] += 1
        c[a] += r
        mu[a] = c[a] / n[a]

    return BanditResult(total_clicks=int(total), pulls=n, clicks=c)


def simulate_explore_and_commit(
    p_true: np.ndarray,
    T: int,
    explore_frac: float,
    rng: np.random.Generator,
) -> BanditResult:
    """
    Explore-and-Commit benchmark (Section 4.3):
    - Explore for explore_frac of horizon with uniform random allocation across arms.
    - Commit to the best empirical CTR from exploration for the remaining horizon.
    """
    K = len(p_true)
    n = np.zeros(K, dtype=np.int64)
    c = np.zeros(K, dtype=np.int64)

    n_explore = int(np.floor(explore_frac * T))
    total = 0

    # Explore
    for _ in range(n_explore):
        a = int(rng.integers(low=0, high=K))
        r = 1 if rng.random() < p_true[a] else 0
        total += r
        n[a] += 1
        c[a] += r

    # If some arms got zero pulls, set CTR = -inf so they won't be picked.
    with np.errstate(divide="ignore", invalid="ignore"):
        ctr_hat = np.where(n > 0, c / n, -np.inf)
    best = _argmax_random_tie(ctr_hat, rng)

    # Commit
    remaining = T - n_explore
    if remaining > 0:
        clicks_commit = int(rng.binomial(remaining, p_true[best]))
        total += clicks_commit
        n[best] += remaining
        c[best] += clicks_commit

    return BanditResult(total_clicks=int(total), pulls=n, clicks=c)


def simulate_pure_llm_greedy(
    p_true: np.ndarray,
    mu_aux: np.ndarray,
    T: int,
    rng: np.random.Generator,
) -> BanditResult:
    """
    Pure LLM benchmark (Section 4.3): greedy policy using predicted CTR.
    """
    K = len(p_true)
    n = np.zeros(K, dtype=np.int64)
    c = np.zeros(K, dtype=np.int64)

    best = _argmax_random_tie(mu_aux, rng)
    clicks = int(rng.binomial(T, p_true[best]))
    n[best] = T
    c[best] = clicks
    return BanditResult(total_clicks=clicks, pulls=n, clicks=c)
