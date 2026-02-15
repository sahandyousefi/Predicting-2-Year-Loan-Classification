"""Penalized spline generalized additive model for PD.

The model is additive on the log-odds scale,

    logit P(y = 1 | x) = b0 + sum_j f_j(x_j),

with each f_j a cubic B-spline on equally spaced knots and a second-order
difference penalty on its coefficients (P-splines; Eilers and Marx, 1996).
It sits between the scorecard and gradient boosting: each input still has a
single curve that a reviewer can read, but the curve is not forced to be
linear in the input or in its Weight of Evidence.

The fit is penalized iteratively reweighted least squares. The same
penalized Hessian gives a Bayesian covariance for the coefficients (Wood,
2017), which yields pointwise bands for the shape functions and the
effective degrees of freedom of each term.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import SplineTransformer

from credit_risk.features.engineering import FEATURE_COLUMNS

_RIDGE = 1e-6

GAM_FEATURES = [c for c in FEATURE_COLUMNS if not c.startswith("log_")]


def _difference_penalty(k: int, order: int = 2) -> np.ndarray:
    d = np.diff(np.eye(k), n=order, axis=0)
    return d.T @ d


class SplineGAM(BaseEstimator, ClassifierMixin):
    """Logistic GAM with one penalized cubic spline per numeric input.

    Parameters
    ----------
    n_knots : int
        Knots per input, boundaries included, equally spaced on the clipped
        range. Each term has ``n_knots + 2`` cubic basis functions.
    lam : float
        Weight of the second-difference penalty. Larger values pull each
        curve towards a straight line, which the penalty leaves untouched.
    clip : tuple of float
        Training quantiles at which inputs are clipped, so the curves are
        flat beyond the range where the data can support them.
    max_iter : int
        Maximum IRLS iterations.
    tol : float
        Convergence tolerance on the relative change in penalized deviance.
    features : list of str, optional
        Inputs to model. Defaults to every numeric column. Log transforms add
        nothing to a spline of the raw input and only make the terms harder
        to identify, so :data:`GAM_FEATURES` leaves them out.
    """

    def __init__(
        self,
        n_knots: int = 8,
        lam: float = 10.0,
        clip: tuple[float, float] = (0.01, 0.99),
        max_iter: int = 100,
        tol: float = 1e-8,
        features: list[str] | None = None,
    ) -> None:
        self.n_knots = n_knots
        self.lam = lam
        self.clip = clip
        self.max_iter = max_iter
        self.tol = tol
        self.features = features

    def _clipped(self, X: pd.DataFrame, column: str) -> np.ndarray:
        lo, hi = self.bounds_[column]
        values = X[column].fillna(self.medians_[column]).to_numpy(float)
        return np.clip(values, lo, hi).reshape(-1, 1)

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        blocks = [np.ones((len(X), 1))]
        for column in self.terms_:
            basis = self.splines_[column].transform(self._clipped(X, column))
            blocks.append(basis - self.basis_means_[column])
        return np.hstack(blocks)

    def fit(self, X: pd.DataFrame, y) -> SplineGAM:
        X = pd.DataFrame(X)
        y = np.asarray(y, dtype=float)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        numeric = X.select_dtypes("number")
        if self.features is not None:
            numeric = numeric[list(self.features)]
        self.medians_ = numeric.median()
        self.bounds_: dict[str, tuple[float, float]] = {}
        self.splines_: dict[str, SplineTransformer] = {}
        self.basis_means_: dict[str, np.ndarray] = {}
        self.terms_: list[str] = []
        for column in numeric.columns:
            filled = numeric[column].fillna(self.medians_[column])
            lo, hi = filled.quantile(list(self.clip))
            if hi <= lo:
                continue
            self.bounds_[column] = (float(lo), float(hi))
            spline = SplineTransformer(
                n_knots=self.n_knots,
                degree=3,
                knots="uniform",
                extrapolation="constant",
            ).fit(self._clipped(numeric, column))
            self.splines_[column] = spline
            basis = spline.transform(self._clipped(numeric, column))
            # Centring makes every term average zero over the training sample.
            self.basis_means_[column] = basis.mean(axis=0)
            self.terms_.append(column)

        B = self._design(X)
        self.slices_: dict[str, slice] = {}
        start = 1
        penalty = np.zeros((B.shape[1], B.shape[1]))
        for column in self.terms_:
            k = self.splines_[column].n_features_out_
            block = slice(start, start + k)
            self.slices_[column] = block
            penalty[block, block] = self.lam * _difference_penalty(k) + _RIDGE * np.eye(
                k
            )
            start += k

        beta = np.zeros(B.shape[1])
        rate = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        beta[0] = np.log(rate / (1 - rate))
        previous = np.inf
        self.converged_ = False
        for iteration in range(1, self.max_iter + 1):
            self.n_iter_ = iteration
            eta = B @ beta
            p = 1.0 / (1.0 + np.exp(-eta))
            w = np.clip(p * (1 - p), 1e-10, None)
            z = eta + (y - p) / w
            hessian = B.T @ (B * w[:, None]) + penalty
            beta = np.linalg.solve(hessian, B.T @ (w * z))
            p = np.clip(1.0 / (1.0 + np.exp(-(B @ beta))), 1e-12, 1 - 1e-12)
            deviance = -2 * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
            objective = deviance + beta @ penalty @ beta
            if abs(previous - objective) <= self.tol * (abs(objective) + 1e-12):
                self.converged_ = True
                break
            previous = objective

        w = p * (1 - p)
        info = B.T @ (B * w[:, None])
        self.covariance_ = np.linalg.inv(info + penalty)
        influence = self.covariance_ @ info
        self.edf_ = {
            c: float(np.trace(influence[s, s])) for c, s in self.slices_.items()
        }
        self.coef_ = beta
        self.deviance_ = float(deviance)
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        return self._design(X) @ self.coef_

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Log-odds contribution of each term for each row.

        The rows sum, with the intercept, to the decision function, so the
        contributions are exact additive attributions.
        """
        B = self._design(X)
        return pd.DataFrame(
            {c: B[:, s] @ self.coef_[s] for c, s in self.slices_.items()},
            index=pd.DataFrame(X).index,
        )

    def shape_functions(self, n_points: int = 50, z: float = 1.96) -> pd.DataFrame:
        """Each term on a grid over its clipped range, with pointwise bands.

        Returns
        -------
        DataFrame
            ``feature``, ``x``, ``f`` (log-odds contribution relative to the
            training average), ``se``, ``lower`` and ``upper``.
        """
        frames = []
        for column in self.terms_:
            lo, hi = self.bounds_[column]
            grid = np.linspace(lo, hi, n_points)
            basis = self.splines_[column].transform(grid.reshape(-1, 1))
            basis = basis - self.basis_means_[column]
            s = self.slices_[column]
            f = basis @ self.coef_[s]
            se = np.sqrt(np.einsum("ij,jk,ik->i", basis, self.covariance_[s, s], basis))
            frames.append(
                pd.DataFrame(
                    {
                        "feature": column,
                        "x": grid,
                        "f": f,
                        "se": se,
                        "lower": f - z * se,
                        "upper": f + z * se,
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)

    def term_table(self) -> pd.DataFrame:
        """Effective degrees of freedom, range of each curve and its direction.

        ``direction`` is +1 when the curve is non-decreasing on the grid, -1
        when non-increasing and 0 otherwise.
        """
        shapes = self.shape_functions()
        rows = []
        for column, curve in shapes.groupby("feature", sort=False):
            steps = np.diff(curve["f"].to_numpy())
            tol = 1e-9 * max(1.0, float(np.abs(curve["f"]).max()))
            if (steps >= -tol).all():
                direction = 1
            elif (steps <= tol).all():
                direction = -1
            else:
                direction = 0
            rows.append(
                {
                    "feature": column,
                    "edf": self.edf_[column],
                    "range": float(curve["f"].max() - curve["f"].min()),
                    "direction": direction,
                }
            )
        table = pd.DataFrame(rows)
        return table.sort_values("range", ascending=False, ignore_index=True)
