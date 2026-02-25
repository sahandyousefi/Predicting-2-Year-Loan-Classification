"""Learning curves and the value of more development data.

Each model is fitted on stratified subsamples of increasing size :math:`n`
drawn without replacement from a training pool and evaluated on a fixed test
sample. Repeating the draw gives a band for every metric at every size.
Discrimination is summarized by AUC, accuracy of the PDs by the Brier
score, and overfitting by the calibration slope, the coefficient
:math:`\\beta` in :math:`\\operatorname{logit} P(y = 1) = \\alpha + \\beta
\\operatorname{logit} \\hat p`, which falls below 1 when the PDs are too
extreme (Cox, 1958).

The mean AUC is fitted with an inverse power law (Figueroa et al., 2012),

.. math::

    \\operatorname{AUC}(n) = a - b\\, n^{-c}, \\qquad b, c > 0,

where :math:`a` is the asymptote of the model family on this population.
The fit gives the projected AUC at larger sizes and the size at which the
gap to the asymptote falls below a tolerance :math:`\\delta`,
:math:`n_\\delta = (b / \\delta)^{1/c}`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.features.engineering import build_xy
from credit_risk.models.linear import make_logistic

MODELS = ("logistic", "hist_gbm")
METRICS = ("auc", "brier", "calibration_slope")


def build_learner(name: str, seed: int = 0) -> Pipeline:
    """Unweighted logistic regression or histogram boosting with early stopping
    disabled, so that the number of trees does not depend on ``n``."""
    if name == "logistic":
        return make_pipeline(StandardScaler(), make_logistic(class_weight=None))
    if name == "hist_gbm":
        return make_pipeline(
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=200,
                max_leaf_nodes=15,
                min_samples_leaf=20,
                early_stopping=False,
                random_state=seed,
            )
        )
    raise ValueError(f"unknown model {name!r}")


def calibration_slope(y: np.ndarray, p: np.ndarray) -> float:
    """Slope of an unpenalized logistic recalibration on the log-odds."""
    z = logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
    model = make_logistic(C=1e6, class_weight=None).fit(z[:, None], y)
    return float(model.coef_.ravel()[0])


def learning_curve(
    df: pd.DataFrame,
    sizes: Sequence[int] = (250, 500, 1000, 2000, 4000, 8000),
    models: Sequence[str] = MODELS,
    repeats: int = 5,
    test_size: float = 0.3,
    seed: int = 0,
) -> pd.DataFrame:
    """Test metrics of every model, size and repeat.

    The test sample is fixed. Sizes larger than the training pool are
    dropped; the largest size is drawn once, since every repeat would use
    the whole pool.
    """
    X, y = build_xy(df)
    y_arr = y.to_numpy()
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y_arr, test_size=test_size, stratify=y_arr, random_state=seed
    )
    sizes = sorted({int(n) for n in sizes if n <= len(X_pool)})
    if not sizes:
        raise ValueError("every size exceeds the training pool")
    rows = []
    for n in sizes:
        n_rep = 1 if n == len(X_pool) else repeats
        for r in range(n_rep):
            if n == len(X_pool):
                idx = np.arange(n)
            else:
                idx, _ = train_test_split(
                    np.arange(len(X_pool)),
                    train_size=n,
                    stratify=y_pool,
                    random_state=seed + 1000 * r + n,
                )
            for name in models:
                model = build_learner(name, seed + r)
                model.fit(X_pool.iloc[idx], y_pool[idx])
                p = model.predict_proba(X_test)[:, 1]
                rows.append(
                    {
                        "model": name,
                        "size": n,
                        "repeat": r,
                        "auc": roc_auc_score(y_test, p),
                        "brier": brier_score_loss(y_test, p),
                        "calibration_slope": calibration_slope(y_test, p),
                    }
                )
    return pd.DataFrame(rows)


def summarize_curve(raw: pd.DataFrame, level: float = 0.9) -> pd.DataFrame:
    """Mean and percentile band of each metric by model and size."""
    alpha = (1.0 - level) / 2.0
    grouped = raw.groupby(["model", "size"])
    out = grouped[list(METRICS)].mean()
    for metric in METRICS:
        out[f"{metric}_low"] = grouped[metric].quantile(alpha)
        out[f"{metric}_high"] = grouped[metric].quantile(1.0 - alpha)
    out["repeats"] = grouped.size()
    return out.reset_index()


@dataclass(frozen=True)
class PowerLaw:
    """:math:`f(n) = a - b n^{-c}` with the standard error of :math:`a`."""

    a: float
    b: float
    c: float
    a_se: float = float("nan")

    def predict(self, n: np.ndarray | float) -> np.ndarray:
        return self.a - self.b * np.power(np.asarray(n, dtype=float), -self.c)

    def size_for_gap(self, delta: float) -> float:
        """Size at which the gap to the asymptote equals ``delta``."""
        if delta <= 0:
            raise ValueError("delta must be positive")
        return float((self.b / delta) ** (1.0 / self.c))


def _power(n: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a - b * np.power(n, -c)


def fit_power_law(sizes: Sequence[float], values: Sequence[float]) -> PowerLaw:
    """Least squares fit of :math:`a - b n^{-c}` with :math:`b, c > 0`.

    Needs at least four sizes, one more than the number of parameters.
    """
    n = np.asarray(sizes, dtype=float)
    v = np.asarray(values, dtype=float)
    if len(n) < 4:
        raise ValueError("at least four sizes are needed")
    p0 = (float(v.max()) + 0.01, 1.0, 0.5)
    params, cov = curve_fit(
        _power,
        n,
        v,
        p0=p0,
        bounds=([0.0, 1e-9, 1e-3], [1.0, np.inf, 3.0]),
        maxfev=20000,
    )
    a_se = float(np.sqrt(cov[0, 0])) if np.isfinite(cov[0, 0]) else float("inf")
    a, b, c = (float(x) for x in params)
    return PowerLaw(a, b, c, a_se=a_se)


def extrapolate(
    summary: pd.DataFrame,
    multiples: Sequence[float] = (2.0, 10.0),
    delta: float = 0.005,
    max_se: float = 0.02,
) -> pd.DataFrame:
    """Power law fit to the mean AUC of each model and its projections.

    When the curve has not yet bent, the asymptote is poorly determined and
    the size needed to approach it is not reported: ``identified`` is false
    when the standard error of :math:`a` exceeds ``max_se``. Projections to a
    small multiple of the largest size remain usable in that case.
    """
    rows = []
    for name, group in summary.groupby("model"):
        group = group.sort_values("size")
        law = fit_power_law(group["size"], group["auc"])
        n_max = float(group["size"].max())
        row = {
            "model": name,
            "asymptote": law.a,
            "asymptote_se": law.a_se,
            "identified": bool(law.a_se <= max_se),
            "b": law.b,
            "c": law.c,
            "largest_size": int(n_max),
            "auc_fitted_at_largest": float(law.predict(n_max)),
            "rmse": float(
                np.sqrt(np.mean((law.predict(group["size"]) - group["auc"]) ** 2))
            ),
        }
        for k in multiples:
            row[f"auc_at_{k:g}x"] = float(law.predict(k * n_max))
        row[f"size_for_gap_{delta:g}"] = (
            law.size_for_gap(delta) if row["identified"] else float("nan")
        )
        rows.append(row)
    return pd.DataFrame(rows)
