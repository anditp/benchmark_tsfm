"""Shared ELO / Bradley-Terry utilities for the benchopt plots."""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit

# Chess / Chatbot Arena / TabArena convention: 400-Elo gap = 91% win rate
ELO_SCALE = 400.0 / math.log(10)
ELO_ANCHOR = 1000.0  # mean Elo across solvers
N_BOOTSTRAP = 200

# Task-aware metric selection: metric column + lower-is-better flag
TASK_METRICS: dict[str, tuple[str, bool]] = {
    "forecasting":       ("objective_wql",               True),
    "classification":    ("objective_balanced_accuracy",  False),
    "anomaly_detection": ("objective_auc_pr",             False),
}


def short_name(name: str) -> str:
    """Strip benchopt parameter bracket from a solver/dataset name."""
    return re.sub(r"\[.*?\]$", "", str(name)).strip()


def build_task_aware_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """Build a (solvers x datasets) pivot by auto-selecting the right metric
    per dataset group.

    Each dataset's metric is normalised to lower-is-better so the BT win
    comparison is uniform. Datasets that are ambiguous, missing, have
    duplicate solvers, or fewer than 2 solvers are silently skipped.

    Returns a DataFrame of shape (n_solvers, n_datasets), or an empty
    DataFrame if no valid datasets are found.
    """
    records: dict[str, dict[str, float]] = {}

    for dataset_name, grp in df.groupby("dataset_name"):
        candidates = []
        for _, (col, lower_is_better) in TASK_METRICS.items():
            if col in grp.columns and grp[col].notna().any():
                candidates.append((col, lower_is_better))
        if len(candidates) != 1:
            continue

        col, lower_is_better = candidates[0]
        rows = grp[["solver_name", col]].dropna(subset=[col])
        if rows["solver_name"].duplicated().any() or len(rows) < 2:
            continue

        values = dict(zip(rows["solver_name"], rows[col]))
        if not lower_is_better:
            values = {s: -v for s, v in values.items()}
        records[str(dataset_name)] = values

    if not records:
        return pd.DataFrame()

    pivot = pd.DataFrame(records).T  # datasets x solvers
    pivot = pivot.dropna(axis=1, how="any").dropna(axis=0, how="any")
    return pivot.T  # solvers x datasets


def pairwise_wins(mat: np.ndarray) -> np.ndarray:
    """Vectorised pairwise-wins tally (lower-is-better convention).

    Parameters
    ----------
    mat : (k, N) array — k solvers, N datasets.

    Returns
    -------
    W : (k, k) float array. W[i, j] = # datasets where solver i beats j,
        ties counted as 0.5 for each side. Diagonal is zero.
    """
    diff = mat[:, None, :] - mat[None, :, :]  # (k, k, N): mat[i] - mat[j]
    W = (diff < 0).sum(axis=-1).astype(np.float64)
    W += (diff == 0).sum(axis=-1).astype(np.float64) * 0.5
    np.fill_diagonal(W, 0.0)
    return W


def fit_bt(W: np.ndarray) -> np.ndarray:
    """Fit Bradley-Terry log-ratings by maximum likelihood.

    Anchors ratings at mean = 0 after the fit (location is unidentified).
    """
    k = W.shape[0]

    def nll(r):
        return -float((W * log_expit(r[:, None] - r[None, :])).sum())

    def grad(r):
        p = expit(-(r[:, None] - r[None, :]))
        return -(W * p).sum(axis=1) + (W.T * (1 - p.T)).sum(axis=1)

    res = minimize(nll, np.zeros(k), jac=grad, method="L-BFGS-B",
                   options={"maxiter": 500, "ftol": 1e-9})
    r = res.x - res.x.mean()
    return r


def elo_table(mat: pd.DataFrame, n_boot: int = N_BOOTSTRAP,
              seed: int = 0) -> pd.DataFrame:
    """Compute per-solver Elo point estimate + 95% bootstrap CI.

    Parameters
    ----------
    mat : (solvers x datasets) DataFrame, lower-is-better values.

    Returns
    -------
    DataFrame sorted by Elo descending with columns:
        solver, elo, ci_low, ci_high, games
    """
    arr = mat.to_numpy(dtype=np.float64)
    k, n = arr.shape
    solvers = list(mat.index)

    elo_full = fit_bt(pairwise_wins(arr)) * ELO_SCALE + ELO_ANCHOR

    rng = np.random.default_rng(seed)
    boots = np.array([
        fit_bt(pairwise_wins(arr[:, rng.integers(0, n, size=n)])) * ELO_SCALE + ELO_ANCHOR
        for _ in range(n_boot)
    ])

    return pd.DataFrame({
        "solver":  [short_name(s) for s in solvers],
        "elo":     elo_full,
        "ci_low":  np.percentile(boots, 2.5,  axis=0),
        "ci_high": np.percentile(boots, 97.5, axis=0),
        "games":   np.full(k, (k - 1) * n, dtype=np.int64),
    }).sort_values("elo", ascending=False).reset_index(drop=True)
