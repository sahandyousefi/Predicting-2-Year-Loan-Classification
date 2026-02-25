"""Time-ordered against random cross-validation under population change.

Model selection by random K-fold cross-validation assumes that the rows are
exchangeable. Credit data are ordered by application date, and the model
will score applicants from later vintages than any it was fitted on. With
vintages :math:`t = 0, \\dots, T - 1` in the development sample, the
expanding-window scheme fits on vintages :math:`< k` and validates on
vintage :math:`k` for :math:`k = k_0, \\dots, T - 1` (Tashman, 2000;
Bergmeir and Benitez, 2012). Both schemes are compared against the AUC of
each candidate refitted on the whole development sample and evaluated on
later vintages that neither scheme sees.

Candidates differ in model family and in the half-life :math:`h` of an
exponential recency weight :math:`w = 2^{-(t_{\\mathrm{ref}} - t)/h}`, where
:math:`t_{\\mathrm{ref}}` is the latest vintage in the training data. Under
drift a short half-life helps the next vintage; a random fold cannot show
that, since its validation rows come from every vintage.

The data come from :func:`drifting_vintages`, whose log-odds coefficients
on revolving utilization and debt ratio move linearly in opposite
directions across vintages, so that the relation between inputs and default
changes over time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.features.engineering import FEATURE_COLUMNS, TARGET, build_xy
from credit_risk.models.linear import make_logistic

VINTAGE_INDEX = "vintage_index"

DEFAULT_CANDIDATES: tuple[tuple[str, float | None], ...] = (
    ("logistic", None),
    ("logistic", 8.0),
    ("logistic", 4.0),
    ("logistic", 2.0),
    ("hist_gbm", None),
    ("hist_gbm", 4.0),
)


def drifting_vintages(
    n_per_vintage: int = 1000,
    n_vintages: int = 12,
    util: tuple[float, float] = (2.6, 0.6),
    debt: tuple[float, float] = (0.2, 1.8),
    base_rate: float = 0.15,
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic applicants by vintage with drifting risk drivers.

    Inputs are drawn by :func:`make_synthetic`. The outcome is redrawn from
    the coefficients of that generator except for utilization and
    :math:`\\log(1 + \\text{debt ratio})`, whose coefficients move linearly
    from the first to the second value of ``util`` and ``debt`` across
    vintages. One driver weakens while the other strengthens, so the
    attainable AUC changes less than the relation itself. The intercept is
    solved for ``base_rate`` over all vintages. Adds ``vintage_index``
    (0 to ``n_vintages - 1``).
    """
    if n_vintages < 3:
        raise ValueError("n_vintages must be at least 3")
    n = n_per_vintage * n_vintages
    df = make_synthetic(SyntheticSpec(n=n, base_rate=base_rate, seed=seed))
    t = np.repeat(np.arange(n_vintages), n_per_vintage)
    frac = t / (n_vintages - 1)
    beta_util = util[0] + (util[1] - util[0]) * frac
    beta_debt = debt[0] + (debt[1] - debt[0]) * frac
    score = (
        -0.035 * (df["age"] - 50)
        + beta_util * (df["rev_util"] - 0.4)
        + beta_debt * np.log1p(df["debt_ratio"])
        - 0.35 * (np.log(df["monthly_inc"]) - 8.5)
        + 0.1 * df["dependents"]
        + 0.45 * df["late_30_59"]
        + 0.6 * df["late_60_89"]
        + 0.8 * df["late_90"]
    ).to_numpy()
    intercept = brentq(lambda b: expit(score + b).mean() - base_rate, -20, 20)
    rng = np.random.default_rng([seed, 28])
    out = df.copy()
    out[TARGET] = (rng.uniform(size=n) < expit(score + intercept)).astype(int)
    out[VINTAGE_INDEX] = t
    return out


def recency_weights(t: np.ndarray, half_life: float | None) -> np.ndarray:
    """:math:`2^{-(\\max t - t)/h}`, or ones when ``half_life`` is None."""
    t = np.asarray(t, dtype=float)
    if half_life is None:
        return np.ones_like(t)
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    return np.power(2.0, -(t.max() - t) / half_life)


def _build(model: str, seed: int) -> Pipeline:
    if model == "logistic":
        return make_pipeline(StandardScaler(), make_logistic(class_weight=None))
    if model == "hist_gbm":
        return make_pipeline(
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=100,
                max_leaf_nodes=15,
                early_stopping=False,
                random_state=seed,
            )
        )
    raise ValueError(f"unknown model {model!r}")


def fit_predict(
    model: str,
    half_life: float | None,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    t_train: np.ndarray,
    X_eval: pd.DataFrame,
    seed: int = 0,
) -> np.ndarray:
    """PDs on ``X_eval`` of a candidate fitted with recency weights."""
    pipe = _build(model, seed)
    weight = recency_weights(t_train, half_life)
    step = pipe.steps[-1][0]
    pipe.fit(X_train, y_train, **{f"{step}__sample_weight": weight})
    return pipe.predict_proba(X_eval)[:, 1]


def random_cv_auc(
    X: pd.DataFrame,
    y: np.ndarray,
    t: np.ndarray,
    model: str,
    half_life: float | None,
    n_splits: int = 5,
    seed: int = 0,
) -> float:
    """Mean AUC over stratified random folds."""
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    scores = []
    for tr, va in folds.split(X, y):
        p = fit_predict(model, half_life, X.iloc[tr], y[tr], t[tr], X.iloc[va], seed)
        scores.append(roc_auc_score(y[va], p))
    return float(np.mean(scores))


def time_cv_auc(
    X: pd.DataFrame,
    y: np.ndarray,
    t: np.ndarray,
    model: str,
    half_life: float | None,
    min_train: int = 4,
    seed: int = 0,
) -> float:
    """Mean AUC of expanding-window folds: fit on vintages below ``k`` and
    validate on vintage ``k``."""
    vintages = np.unique(t)
    if len(vintages) <= min_train:
        raise ValueError("min_train leaves no validation vintage")
    scores = []
    for k in vintages[min_train:]:
        tr, va = t < k, t == k
        p = fit_predict(model, half_life, X[tr], y[tr], t[tr], X[va], seed)
        scores.append(roc_auc_score(y[va], p))
    return float(np.mean(scores))


def _label(model: str, half_life: float | None) -> str:
    return f"{model}, h={'none' if half_life is None else f'{half_life:g}'}"


@dataclass
class TemporalCVResult:
    candidates: pd.DataFrame
    selection: pd.DataFrame


def temporal_cv_study(
    candidates: Sequence[tuple[str, float | None]] = DEFAULT_CANDIDATES,
    n_per_vintage: int = 1000,
    n_vintages: int = 12,
    n_future: int = 2,
    min_train: int = 4,
    util: tuple[float, float] = (2.6, 0.6),
    debt: tuple[float, float] = (0.2, 1.8),
    repeats: int = 3,
    seed: int = 0,
) -> TemporalCVResult:
    """Cross-validated and future AUC of every candidate, and the choice made
    by each scheme.

    The last ``n_future`` vintages are held out as the future sample. For each
    repeat a new data set is drawn. ``optimism`` is the cross-validated AUC
    minus the future AUC; ``regret`` is the best future AUC minus the future
    AUC of the candidate a scheme selects.
    """
    if n_future < 1 or n_vintages - n_future <= min_train:
        raise ValueError("too few development vintages for the time-ordered folds")
    rows = []
    for r in range(repeats):
        df = drifting_vintages(n_per_vintage, n_vintages, util, debt, seed=seed + r)
        X, y_series = build_xy(df)
        X = X[FEATURE_COLUMNS]
        y = y_series.to_numpy()
        t = df[VINTAGE_INDEX].to_numpy()
        dev = t < n_vintages - n_future
        X_dev, y_dev, t_dev = X[dev], y[dev], t[dev]
        for model, half_life in candidates:
            p_future = fit_predict(
                model, half_life, X_dev, y_dev, t_dev, X[~dev], seed + r
            )
            rows.append(
                {
                    "repeat": r,
                    "candidate": _label(model, half_life),
                    "random_cv": random_cv_auc(
                        X_dev, y_dev, t_dev, model, half_life, seed=seed + r
                    ),
                    "time_cv": time_cv_auc(
                        X_dev, y_dev, t_dev, model, half_life, min_train, seed + r
                    ),
                    "future": roc_auc_score(y[~dev], p_future),
                }
            )
    runs = pd.DataFrame(rows)
    runs["optimism_random"] = runs["random_cv"] - runs["future"]
    runs["optimism_time"] = runs["time_cv"] - runs["future"]
    order = [_label(m, h) for m, h in candidates]
    table = runs.groupby("candidate", sort=False).mean(numeric_only=True)
    table = table.drop(columns="repeat").loc[order].reset_index()
    return TemporalCVResult(table, selection_table(runs))


def selection_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per scheme: the candidate selected most often, mean future AUC of the
    selected candidate, mean regret and mean Spearman correlation between the
    cross-validated and future rankings."""
    rows = []
    for scheme in ("random_cv", "time_cv"):
        chosen, future, regret, rho = [], [], [], []
        for _, group in runs.groupby("repeat"):
            pick = group.loc[group[scheme].idxmax()]
            chosen.append(pick["candidate"])
            future.append(pick["future"])
            regret.append(group["future"].max() - pick["future"])
            rho.append(spearmanr(group[scheme], group["future"])[0])
        rows.append(
            {
                "scheme": scheme,
                "selected": pd.Series(chosen).mode().iloc[0],
                "times_selected": int(pd.Series(chosen).value_counts().iloc[0]),
                "future_auc_of_selected": float(np.mean(future)),
                "regret": float(np.mean(regret)),
                "rank_correlation": float(np.nanmean(rho)),
            }
        )
    return pd.DataFrame(rows)
