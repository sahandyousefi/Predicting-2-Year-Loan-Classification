"""Choice of calibration map by cross-validation, and its effect on decisions.

Three maps from a model score :math:`p` to a calibrated PD are compared:

* Platt scaling, :math:`\\operatorname{logit} q = a \\operatorname{logit} p + c`
  (Platt, 1999), a two-parameter family that can shift and scale log-odds;
* isotonic regression, the monotone step function that minimizes squared
  error (Zadrozny and Elkan, 2002), flexible but prone to overfit on small
  samples;
* beta calibration, :math:`\\operatorname{logit} q = a \\ln p - b \\ln(1 - p)
  + c` with :math:`a, b \\ge 0` (Kull et al., 2017), which contains Platt
  scaling on log-odds as the case :math:`a = b` and the identity map, and can
  also correct scores that are too extreme on one side only.

The map is selected by cross-validated log loss on the calibration sample,
a strictly proper score, and its effect is measured where it matters for
lending: the approval rate, bad rate and profit at the break-even cut-off
:math:`\\mathrm{PD}^* = m / (m + \\mathrm{LGD})`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

from credit_risk.config import CostConfig
from credit_risk.evaluation.calibration import expected_calibration_error
from credit_risk.evaluation.thresholds import breakeven_pd
from credit_risk.models.linear import logistic_regression

_EPS = 1e-6


class Calibrator(Protocol):
    def fit(self, p, y) -> Calibrator: ...

    def predict(self, p) -> np.ndarray: ...


def _clip(p) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)


class IdentityCalibrator:
    def fit(self, p, y) -> IdentityCalibrator:
        return self

    def predict(self, p) -> np.ndarray:
        return _clip(p)


class PlattCalibrator:
    """Logistic regression on the log-odds of the score."""

    def fit(self, p, y) -> PlattCalibrator:
        x = logit(_clip(p))[:, None]
        self.model_ = logistic_regression(C=1e6, max_iter=1000).fit(x, y)
        return self

    def predict(self, p) -> np.ndarray:
        return self.model_.predict_proba(logit(_clip(p))[:, None])[:, 1]


class IsotonicCalibrator:
    def fit(self, p, y) -> IsotonicCalibrator:
        self.model_ = IsotonicRegression(
            y_min=_EPS, y_max=1 - _EPS, out_of_bounds="clip"
        ).fit(np.asarray(p, dtype=float), np.asarray(y, dtype=float))
        return self

    def predict(self, p) -> np.ndarray:
        return _clip(self.model_.predict(np.asarray(p, dtype=float)))


class BetaCalibrator:
    """Beta calibration with non-negative shape parameters.

    If the unconstrained fit gives a negative coefficient, that feature is
    dropped and the model refitted, as proposed by Kull et al. (2017).
    """

    def _features(self, p) -> np.ndarray:
        q = _clip(p)
        return np.column_stack([np.log(q), -np.log(1 - q)])

    def fit(self, p, y) -> BetaCalibrator:
        X = self._features(p)
        keep = np.array([True, True])
        for _ in range(2):
            model = logistic_regression(C=1e6, max_iter=1000).fit(X[:, keep], y)
            coef = np.zeros(2)
            coef[keep] = model.coef_.ravel()
            if (coef >= 0).all():
                break
            keep = keep & (coef > 0)
            if not keep.any():
                coef = np.zeros(2)
                model = logistic_regression(C=1e6).fit(np.zeros((len(y), 1)), y)
                break
        self.a_, self.b_ = float(coef[0]), float(coef[1])
        self.c_ = float(model.intercept_[0])
        return self

    def predict(self, p) -> np.ndarray:
        X = self._features(p)
        return expit(self.a_ * X[:, 0] + self.b_ * X[:, 1] + self.c_)


CALIBRATORS: dict[str, Callable[[], Calibrator]] = {
    "none": IdentityCalibrator,
    "platt": PlattCalibrator,
    "isotonic": IsotonicCalibrator,
    "beta": BetaCalibrator,
}


def calibration_scores(y, q, n_bins: int = 10) -> dict[str, float]:
    return {
        "log_loss": float(log_loss(y, _clip(q), labels=[0, 1])),
        "brier": float(brier_score_loss(y, q)),
        "ece": expected_calibration_error(y, q, n_bins),
    }


def cross_validate_calibrators(
    p,
    y,
    methods=("none", "platt", "isotonic", "beta"),
    n_splits: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Out-of-fold log loss, Brier score and ECE of each calibration map.

    Each map is fitted on ``n_splits - 1`` folds of the calibration sample and
    scored on the remaining fold, so flexible maps pay for overfitting.
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    folds = list(
        StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(p[:, None], y)
    )
    rows = []
    for name in methods:
        oof = np.empty(len(p))
        for tr, te in folds:
            oof[te] = CALIBRATORS[name]().fit(p[tr], y[tr]).predict(p[te])
        rows.append({"method": name, **calibration_scores(y, oof)})
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


def select_calibrator(cv_table: pd.DataFrame) -> str:
    """Method with the lowest cross-validated log loss."""
    return str(cv_table.sort_values("log_loss")["method"].iloc[0])


def decision_effect(
    p_cal, y_cal, p_test, y_test, cost: CostConfig, methods=None
) -> pd.DataFrame:
    """Test-sample calibration and decisions at the break-even cut-off.

    Each map is fitted on the whole calibration sample. Applicants with a
    calibrated PD below :math:`\\mathrm{PD}^*` are approved.
    """
    methods = methods or list(CALIBRATORS)
    cutoff = breakeven_pd(cost)
    y = np.asarray(y_test, dtype=int)
    gain = np.where(y == 1, -cost.lgd, cost.margin) * cost.ead
    rows = []
    for name in methods:
        q = CALIBRATORS[name]().fit(p_cal, y_cal).predict(p_test)
        approved = q < cutoff
        rows.append(
            {
                "method": name,
                **calibration_scores(y, q),
                "mean_pd": float(q.mean()),
                "approval_rate": float(approved.mean()),
                "bad_rate_approved": float(y[approved].mean())
                if approved.any()
                else 0.0,
                "profit_per_applicant": float(gain[approved].sum() / len(y)),
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["cutoff"] = cutoff
    out.attrs["observed_rate"] = float(y.mean())
    return out
