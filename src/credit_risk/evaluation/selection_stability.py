"""Stability of feature selection across bootstrap samples.

A selection procedure applied to :math:`M` resamples of the data gives a
binary matrix :math:`Z \\in \\{0, 1\\}^{M \\times d}`, with :math:`Z_{if} = 1`
when feature :math:`f` is selected in run :math:`i`. With
:math:`\\hat p_f` the selection frequency of feature :math:`f`,
:math:`s_f^2 = \\frac{M}{M-1}\\hat p_f(1 - \\hat p_f)` its unbiased variance
and :math:`\\bar k` the mean number of selected features, the stability
estimator of Nogueira et al. (2018) is

.. math::

    \\hat\\Phi(Z) = 1 - \\frac{\\frac{1}{d}\\sum_{f=1}^{d} s_f^2}
    {\\frac{\\bar k}{d}\\left(1 - \\frac{\\bar k}{d}\\right)}.

It equals 1 when every run selects the same set, has expectation 0 when
each run draws its set at random with the same sizes, and is defined for
selections of varying size, which an L1 penalty or a threshold produces.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.features.engineering import FEATURE_COLUMNS, build_xy
from credit_risk.features.woe import WoEBinner
from credit_risk.models.linear import make_logistic

Selector = Callable[[pd.DataFrame, np.ndarray], np.ndarray]


def nogueira_stability(Z: np.ndarray) -> float:
    """Stability :math:`\\hat\\Phi` of a binary selection matrix of shape (M, d).

    Raises
    ------
    ValueError
        With fewer than two runs, or when every run selects none or all of
        the features, where the measure is undefined.
    """
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2 or Z.shape[0] < 2:
        raise ValueError("Z must be a matrix with at least two runs")
    m, d = Z.shape
    k_bar = Z.sum(axis=1).mean()
    denom = (k_bar / d) * (1.0 - k_bar / d)
    if denom <= 0:
        raise ValueError("stability is undefined when no or all features are selected")
    p = Z.mean(axis=0)
    s2 = m / (m - 1) * p * (1.0 - p)
    return float(1.0 - s2.mean() / denom)


def stability_interval(
    Z: np.ndarray, level: float = 0.95, n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval of :math:`\\hat\\Phi` over the runs.

    Runs are resampled with replacement; resamples in which the measure is
    undefined are skipped.
    """
    Z = np.asarray(Z, dtype=float)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(Z), len(Z))
        try:
            values.append(nogueira_stability(Z[idx]))
        except ValueError:
            continue
    if not values:
        return float("nan"), float("nan")
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(values, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def l1_selector(C: float) -> Selector:
    """Features with a non-zero coefficient in an L1 logistic regression on
    standardized inputs."""

    def select(X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        model = make_pipeline(
            StandardScaler(), make_logistic(C=C, l1_ratio=1.0, class_weight=None)
        )
        model.fit(X, y)
        return np.abs(model[-1].coef_.ravel()) > 1e-8

    return select


def iv_selector(threshold: float | None = 0.02, top_k: int | None = None) -> Selector:
    """Features with Information Value at or above ``threshold``, or the
    ``top_k`` features by Information Value."""
    if (threshold is None) == (top_k is None):
        raise ValueError("give exactly one of threshold and top_k")

    def select(X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        iv = WoEBinner().fit(X, y).iv_.reindex(X.columns).to_numpy()
        if top_k is not None:
            chosen = np.zeros(len(iv), dtype=bool)
            chosen[np.argsort(-iv, kind="stable")[:top_k]] = True
            return chosen
        return iv >= threshold

    return select


def default_selectors(
    C_grid: Sequence[float] = (0.002, 0.005, 0.02, 0.1),
    iv_threshold: float = 0.02,
    top_k: int = 5,
) -> dict[str, Selector]:
    selectors = {f"l1 C={C:g}": l1_selector(C) for C in C_grid}
    selectors[f"iv >= {iv_threshold:g}"] = iv_selector(threshold=iv_threshold)
    selectors[f"iv top {top_k}"] = iv_selector(threshold=None, top_k=top_k)
    return selectors


def selection_matrix(
    X: pd.DataFrame,
    y: np.ndarray,
    selector: Selector,
    n_boot: int = 50,
    seed: int = 0,
) -> np.ndarray:
    """Selections on ``n_boot`` bootstrap samples, shape (n_boot, d).

    The same seed gives the same resamples for every selector, so that
    selectors are compared on identical data.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        rows.append(selector(X.iloc[idx], y[idx]))
    return np.vstack(rows).astype(int)


@dataclass
class StabilityResult:
    summary: pd.DataFrame
    frequencies: pd.DataFrame


def selection_stability_study(
    df: pd.DataFrame,
    selectors: dict[str, Selector] | None = None,
    n_boot: int = 50,
    level: float = 0.95,
    seed: int = 0,
) -> StabilityResult:
    """Stability and selection frequencies of each selector.

    ``summary`` holds the mean and range of the number of selected features,
    :math:`\\hat\\Phi` with a bootstrap interval over the runs, and the mean
    pairwise Jaccard index for comparison. ``frequencies`` holds
    :math:`\\hat p_f` per feature and selector.
    """
    selectors = selectors or default_selectors()
    X, y = build_xy(df)
    X = X[FEATURE_COLUMNS]
    rows, freqs = [], {}
    for name, selector in selectors.items():
        Z = selection_matrix(X, y.to_numpy(), selector, n_boot, seed)
        k = Z.sum(axis=1)
        try:
            phi = nogueira_stability(Z)
            lo, hi = stability_interval(Z, level, seed=seed)
        except ValueError:
            phi, lo, hi = float("nan"), float("nan"), float("nan")
        rows.append(
            {
                "selector": name,
                "mean_selected": float(k.mean()),
                "min_selected": int(k.min()),
                "max_selected": int(k.max()),
                "stability": phi,
                "ci_low": lo,
                "ci_high": hi,
                "mean_jaccard": mean_jaccard(Z),
            }
        )
        freqs[name] = Z.mean(axis=0)
    frequencies = pd.DataFrame(freqs, index=pd.Index(FEATURE_COLUMNS, name="feature"))
    return StabilityResult(pd.DataFrame(rows), frequencies.reset_index())


def mean_jaccard(Z: np.ndarray) -> float:
    """Mean Jaccard index over pairs of runs; pairs of empty sets count as 1."""
    Z = np.asarray(Z, dtype=bool)
    inter = Z.astype(int) @ Z.T.astype(int)
    size = Z.sum(axis=1)
    union = size[:, None] + size[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        jac = np.where(union > 0, inter / union, 1.0)
    iu = np.triu_indices(len(Z), k=1)
    return float(jac[iu].mean())
