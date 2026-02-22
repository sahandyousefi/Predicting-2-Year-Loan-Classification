"""Two-stage LGD model and downturn LGD.

Realized LGD of retail exposures is bimodal: many defaulted accounts cure and
lose almost nothing, the rest lose a fraction spread over the unit interval.
A two-stage model separates the two:

.. math::

    \\mathbb{E}[\\mathrm{LGD} \\mid x] = \\{1 - \\pi(x)\\}\\,\\mu(x),

with :math:`\\pi` the cure probability from a logistic regression and
:math:`\\mu` the expected loss given no cure from a fractional logit, the
Bernoulli quasi-likelihood regression of Papke and Wooldridge (1996) for a
response in :math:`[0, 1]`.

Downturn LGD is estimated in three ways, since no single method is standard:
the default-weighted LGD observed in the worst years; the two-stage model
with the annual default rate as a macro covariate, evaluated at a downturn
default rate; and the LGD implied by the model of Frye and Jacobs (2012), in
which LGD rises with the conditional default rate so that expected loss and
default rate share one systematic factor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from credit_risk.models.linear import logistic_regression


def _fractional_logit(X: np.ndarray, y: np.ndarray, C: float) -> LogisticRegression:
    # Each row enters twice, as a 1 with weight y and a 0 with weight 1 - y.
    n = len(y)
    return logistic_regression(C=C, max_iter=5000).fit(
        np.vstack([X, X]),
        np.r_[np.ones(n), np.zeros(n)],
        sample_weight=np.r_[y, 1.0 - y],
    )


class FractionalLogitLGD:
    """One-stage fractional logit on realized LGD, the benchmark model."""

    def __init__(self, C: float = 1.0) -> None:
        self.C = C

    def fit(self, X, lgd) -> FractionalLogitLGD:
        X = np.asarray(X, dtype=float)
        self.scaler_ = StandardScaler().fit(X)
        y = np.clip(np.asarray(lgd, dtype=float), 0.0, 1.0)
        self.model_ = _fractional_logit(self.scaler_.transform(X), y, self.C)
        return self

    def predict(self, X) -> np.ndarray:
        Z = self.scaler_.transform(np.asarray(X, dtype=float))
        return self.model_.predict_proba(Z)[:, 1]


class TwoStageLGD:
    """Cure probability times expected loss given no cure."""

    def __init__(self, C: float = 1.0) -> None:
        self.C = C

    def fit(self, X, lgd, cured) -> TwoStageLGD:
        X = np.asarray(X, dtype=float)
        lgd = np.clip(np.asarray(lgd, dtype=float), 0.0, 1.0)
        cured = np.asarray(cured, dtype=int)
        if not 0 < cured.mean() < 1:
            raise ValueError("both cured and non-cured accounts are required")
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.cure_ = logistic_regression(C=self.C, max_iter=5000).fit(Z, cured)
        loss = cured == 0
        self.loss_ = _fractional_logit(Z[loss], lgd[loss], self.C)
        return self

    def predict_components(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Cure probability and expected loss given no cure."""
        Z = self.scaler_.transform(np.asarray(X, dtype=float))
        return self.cure_.predict_proba(Z)[:, 1], self.loss_.predict_proba(Z)[:, 1]

    def predict(self, X) -> np.ndarray:
        cure, loss = self.predict_components(X)
        return (1.0 - cure) * loss


def lgd_metrics(lgd, pred) -> dict[str, float]:
    """MAE, RMSE, R squared and mean bias of predicted against realized LGD."""
    y = np.asarray(lgd, dtype=float)
    p = np.asarray(pred, dtype=float)
    resid = y - p
    return {
        "mae": float(np.abs(resid).mean()),
        "rmse": float(np.sqrt((resid**2).mean())),
        "r2": float(1 - (resid**2).sum() / ((y - y.mean()) ** 2).sum()),
        "bias": float(p.mean() - y.mean()),
    }


def compare_lgd_models(
    X_train, lgd_train, cured_train, X_test, lgd_test, cured_test
) -> pd.DataFrame:
    """Long-run mean, one-stage and two-stage models on a holdout."""
    two = TwoStageLGD().fit(X_train, lgd_train, cured_train)
    preds = {
        "Long-run mean": np.full(len(lgd_test), float(np.mean(lgd_train))),
        "Fractional logit": FractionalLogitLGD()
        .fit(X_train, lgd_train)
        .predict(X_test),
        "Two-stage": two.predict(X_test),
    }
    rows = [{"model": k, **lgd_metrics(lgd_test, v)} for k, v in preds.items()]
    table = pd.DataFrame(rows)
    cure, _ = two.predict_components(X_test)
    table["cure_auc"] = [np.nan, np.nan, roc_auc_score(cured_test, cure)]
    return table


def frye_jacobs_lgd(pd_long_run, elgd, rho, conditional_dr) -> np.ndarray:
    """Conditional LGD of Frye and Jacobs (2012).

    With expected LGD ``elgd`` and expected loss ``pd * elgd``, the loss rate
    and the default rate are driven by the same factor, which gives

    ``LGD(dr) = Phi(Phi^-1(dr) - k) / dr``,
    ``k = (Phi^-1(pd) - Phi^-1(pd * elgd)) / sqrt(1 - rho)``.

    At ``dr = pd`` the result is close to, but not exactly, ``elgd``.
    """
    p = np.asarray(pd_long_run, dtype=float)
    k = (norm.ppf(p) - norm.ppf(p * np.asarray(elgd, dtype=float))) / np.sqrt(1 - rho)
    dr = np.asarray(conditional_dr, dtype=float)
    return norm.cdf(norm.ppf(dr) - k) / dr


def downturn_years(default_rate: pd.Series, share: float = 0.1) -> list:
    """Years with the highest default rates, at least one."""
    k = max(1, int(round(share * len(default_rate))))
    return list(default_rate.sort_values(ascending=False).index[:k])


def downturn_lgd(
    frame: pd.DataFrame,
    features: list[str],
    year: str = "year",
    share: float = 0.1,
    exposures_per_year: float | None = None,
    confidence: float = 0.999,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Long-run and downturn LGD by several methods.

    Parameters
    ----------
    frame : DataFrame
        Defaulted accounts with ``features``, ``lgd``, ``cured`` and ``year``.
    exposures_per_year : float, optional
        Performing accounts per year. When given, the annual default rate is
        defaults divided by this number and the Frye-Jacobs estimate is
        reported; otherwise each year's share of all defaults stands in for
        the rate, which ranks the years the same way.

    Returns
    -------
    table : DataFrame
        One row per method with its LGD estimate.
    context : dict
        Long-run default rate, asset correlation and downturn default rate.
    """
    from credit_risk.portfolio.capital import conditional_pd
    from credit_risk.portfolio.pit_ttc import estimate_asset_correlation

    counts = frame.groupby(year).size()
    rate = counts / (exposures_per_year or counts.sum())
    bad = downturn_years(rate, share)
    in_bad = frame[year].isin(bad).to_numpy()
    X = frame[features].to_numpy(dtype=float)
    lgd = frame["lgd"].to_numpy(dtype=float)
    cured = frame["cured"].to_numpy(dtype=int)

    macro = norm.ppf(np.clip(rate.reindex(frame[year]).to_numpy(), 1e-6, 1 - 1e-6))
    base = TwoStageLGD().fit(X, lgd, cured)
    with_macro = TwoStageLGD().fit(np.column_stack([X, macro]), lgd, cured)
    dr_bad = float(rate.loc[bad].mean())
    macro_bad = np.full(len(X), norm.ppf(dr_bad))

    rows = {
        "Long-run, default-weighted": float(lgd.mean()),
        "Long-run, year-weighted": float(frame.groupby(year)["lgd"].mean().mean()),
        "Two-stage model, long-run": float(base.predict(X).mean()),
        "Observed in downturn years": float(lgd[in_bad].mean()),
        "Two-stage model with macro at downturn rate": float(
            with_macro.predict(np.column_stack([X, macro_bad])).mean()
        ),
    }
    context = {"downturn_default_rate": dr_bad, "downturn_years": float(len(bad))}
    if exposures_per_year:
        pd_lr = float(rate.mean())
        rho = estimate_asset_correlation(rate.to_numpy(), exposures_per_year)
        cdr = float(conditional_pd(pd_lr, rho, norm.ppf(1 - confidence)))
        rows["Frye-Jacobs at downturn rate"] = float(
            frye_jacobs_lgd(pd_lr, lgd.mean(), rho, dr_bad)
        )
        rows[f"Frye-Jacobs at {confidence:.1%} conditional rate"] = float(
            frye_jacobs_lgd(pd_lr, lgd.mean(), rho, cdr)
        )
        context.update({"long_run_default_rate": pd_lr, "rho": rho, "cdr": cdr})
    table = pd.DataFrame({"method": list(rows), "lgd": list(rows.values())})
    return table, context
