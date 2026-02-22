"""Friedman's H-statistic for pairwise interactions.

For a model :math:`f` on the log-odds scale and inputs :math:`j, k`, let
:math:`PD_j`, :math:`PD_k` and :math:`PD_{jk}` be the partial dependence
functions, centred to mean zero over the sample. Friedman and Popescu (2008)
define

.. math::

    H^2_{jk} = \\frac{\\sum_i [PD_{jk}(x_{ij}, x_{ik}) - PD_j(x_{ij})
    - PD_k(x_{ik})]^2}{\\sum_i PD_{jk}(x_{ij}, x_{ik})^2},

the share of the joint effect of the two inputs that is not the sum of their
separate effects. It is zero when :math:`f` is additive in the pair.

The ratio is unstable for inputs with weak effects, where both terms are
small, so inference uses the unnormalized statistic
:math:`H^{abs}_{jk} = \\{n^{-1} \\sum_i [PD_{jk} - PD_j - PD_k]^2\\}^{1/2}`,
the root mean interaction effect in log-odds units.

A fitted model shows some interaction even when the data have none, so each
statistic is compared with its distribution under an additive model: outcomes
are drawn from a boosting model restricted to one input per tree, the model
is refitted on them, and the statistic is recomputed. A pair is flagged when
it lies above the Bonferroni-corrected upper limit of a normal prediction
interval for one more draw from that distribution, whose mean and standard
deviation are estimated from the refits.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import t as t_dist
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from credit_risk.features.engineering import (
    FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    add_engineered_features,
)

Predict = Callable[[pd.DataFrame], np.ndarray]


def log_odds(model) -> Predict:
    """Prediction function returning the log-odds of a fitted classifier."""

    def predict(X: pd.DataFrame) -> np.ndarray:
        p = model.predict_proba(X)[:, 1]
        return logit(np.clip(p, 1e-9, 1 - 1e-9))

    return predict


def _partial_dependence(
    predict: Predict, sample: pd.DataFrame, columns: Sequence[str]
) -> np.ndarray:
    """Centred partial dependence of ``columns`` at each sample point."""
    m = len(sample)
    grid = pd.concat([sample] * m, ignore_index=True)
    for col in columns:
        grid[col] = np.repeat(sample[col].to_numpy(), m)
    values = np.asarray(predict(grid), dtype=float).reshape(m, m).mean(axis=1)
    return values - values.mean()


def h_statistic(
    predict: Predict,
    X: pd.DataFrame,
    features: Sequence[str] | None = None,
    n_points: int = 100,
    seed: int = 0,
) -> pd.DataFrame:
    """:math:`H^2` and :math:`H` for every pair of ``features``.

    The partial dependences are evaluated at ``n_points`` rows drawn from
    ``X`` and averaged over the same rows, which costs ``n_points ** 2``
    predictions per feature and per pair.
    """
    features = list(features or X.columns)
    rng = np.random.default_rng(seed)
    size = min(n_points, len(X))
    sample = X.iloc[rng.choice(len(X), size=size, replace=False)]
    sample = sample.reset_index(drop=True)
    single = {f: _partial_dependence(predict, sample, [f]) for f in features}
    rows = []
    for a, b in combinations(features, 2):
        joint = _partial_dependence(predict, sample, [a, b])
        denom = float((joint**2).sum())
        num = float(((joint - single[a] - single[b]) ** 2).sum())
        h2 = num / denom if denom > 0 else float("nan")
        rows.append(
            {
                "feature_a": a,
                "feature_b": b,
                "h2": h2,
                "h": np.sqrt(h2),
                "h_abs": np.sqrt(num / size),
            }
        )
    return pd.DataFrame(rows)


def _engineer(X: pd.DataFrame) -> pd.DataFrame:
    return add_engineered_features(X)[FEATURE_COLUMNS]


def boosted_model(seed: int = 0) -> Pipeline:
    """Histogram boosting on the engineered features of the raw inputs."""
    gbm = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=seed,
    )
    return Pipeline([("prep", FunctionTransformer(_engineer)), ("m", gbm)])


def additive_model(n_features: int, seed: int = 0) -> HistGradientBoostingClassifier:
    """Boosting with one input per tree, an additive model on the log-odds."""
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        interaction_cst=[[i] for i in range(n_features)],
        random_state=seed,
    )


def interaction_study(
    X: pd.DataFrame,
    y,
    features: Sequence[str] | None = None,
    n_points: int = 80,
    n_null: int = 19,
    alpha: float = 0.05,
    make_model: Callable[[int], Any] = boosted_model,
    seed: int = 0,
) -> pd.DataFrame:
    """H-statistics of a fitted model with a reference under no interaction.

    Parameters
    ----------
    X, y
        Raw inputs and outcomes.
    features
        Inputs to pair; the raw model inputs by default.
    n_points
        Sample size for the partial dependences.
    n_null
        Number of refits on outcomes drawn from the additive model; at
        least 3.
    alpha
        Family-wise error rate of the flags over all pairs.
    make_model
        Factory taking a seed and returning an unfitted classifier on ``X``.
    """
    if n_null < 3:
        raise ValueError("n_null must be at least 3")
    features = list(features or [c for c in REQUIRED_COLUMNS if c in X.columns])
    y = np.asarray(y, dtype=int)
    model = make_model(seed).fit(X, y)
    table = h_statistic(log_odds(model), X, features, n_points, seed)

    additive = additive_model(len(features), seed).fit(X[features], y)
    p_add = additive.predict_proba(X[features])[:, 1]
    rng = np.random.default_rng(seed + 1)
    null = []
    for b in range(n_null):
        y_star = (rng.random(len(y)) < p_add).astype(int)
        refit = make_model(seed + b + 1).fit(X, y_star)
        null.append(h_statistic(log_odds(refit), X, features, n_points, seed))
    draws = np.column_stack([t["h_abs"] for t in null])
    table["null_mean"] = draws.mean(axis=1)
    table["null_sd"] = draws.std(axis=1, ddof=1)
    table["z"] = (table["h_abs"] - table["null_mean"]) / table["null_sd"]
    # Upper limit of a t prediction interval for one more null draw, since the
    # mean and sd come from n_null refits; Bonferroni over all pairs.
    limit = t_dist.ppf(1 - alpha / len(table), n_null - 1) * np.sqrt(1 + 1 / n_null)
    table["flagged"] = table["z"] > limit
    return table.sort_values("h_abs", ascending=False).reset_index(drop=True)
