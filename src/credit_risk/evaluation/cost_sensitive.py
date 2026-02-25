"""Cost-sensitive training against post-hoc thresholding.

Approving applicant :math:`i` earns :math:`m_i E_i` if the loan performs and
loses :math:`L_i E_i` if it defaults, with margin :math:`m_i`, loss given
default :math:`L_i` and exposure :math:`E_i`. Declining earns nothing. With a
calibrated PD :math:`p_i` the expected value of approval is positive when

.. math::

    p_i < \\frac{m_i}{m_i + L_i},

the applicant-level break-even PD (Elkan, 2001). The same decisions can be
sought by training instead: weighting each training row by the cost of
misclassifying it, :math:`L_i E_i` for a default and :math:`m_i E_i` for a
good loan, and declining when the weighted model's score reaches 0.5
(Zadrozny et al., 2003). Weighting moves the scores away from probabilities,
so the second route gives decisions but no usable PDs.

Strategies compared on the same split:

* ``applicant_cutoff``: unweighted model, decline at the applicant's
  break-even PD.
* ``global_cutoff``: unweighted model, one cut-off chosen to maximize
  realized profit on a validation sample.
* ``class_weight``: classes weighted by the mean misclassification cost of
  each class, decline at 0.5.
* ``example_weight``: each row weighted by its own misclassification cost,
  decline at 0.5.
* ``balanced``: classes weighted to equal total weight, decline at 0.5, a
  common default that ignores costs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.evaluation.calibration import expected_calibration_error
from credit_risk.features.engineering import FEATURE_COLUMNS, build_xy
from credit_risk.models.linear import make_logistic

STRATEGIES = (
    "applicant_cutoff",
    "global_cutoff",
    "class_weight",
    "example_weight",
    "balanced",
)


def applicant_costs(
    df: pd.DataFrame,
    margin: float = 0.08,
    lgd_secured: float = 0.25,
    lgd_unsecured: float = 0.55,
    ead_multiple: float = 3.0,
    ead_bounds: tuple[float, float] = (1000.0, 50000.0),
) -> pd.DataFrame:
    """Illustrative exposure, LGD and margin per applicant.

    Exposure is a multiple of monthly income within bounds; LGD is lower for
    applicants with a real estate loan, taken as a proxy for collateral. The
    benchmark has no loan amount or collateral, so these are assumptions of
    the study, not data.
    """
    ead = np.clip(ead_multiple * df["monthly_inc"].to_numpy(float), *ead_bounds)
    secured = df["real_estate"].to_numpy(float) > 0
    lgd = np.where(secured, lgd_secured, lgd_unsecured)
    return pd.DataFrame(
        {"ead": ead, "lgd": lgd, "margin": np.full(len(df), margin)}, index=df.index
    )


def breakeven(costs: pd.DataFrame) -> np.ndarray:
    """Applicant-level break-even PD :math:`m_i / (m_i + L_i)`."""
    return (costs["margin"] / (costs["margin"] + costs["lgd"])).to_numpy()


def misclassification_cost(y: np.ndarray, costs: pd.DataFrame) -> np.ndarray:
    """Cost of the wrong decision: approving a default or declining a good."""
    loss = (costs["lgd"] * costs["ead"]).to_numpy()
    forgone = (costs["margin"] * costs["ead"]).to_numpy()
    return np.where(np.asarray(y) == 1, loss, forgone)


def realized_profit(
    y: np.ndarray, approve: np.ndarray, costs: pd.DataFrame
) -> np.ndarray:
    """Profit per applicant of the decisions on realized outcomes."""
    gain = np.where(
        np.asarray(y) == 1,
        -(costs["lgd"] * costs["ead"]).to_numpy(),
        (costs["margin"] * costs["ead"]).to_numpy(),
    )
    return np.where(approve, gain, 0.0)


def _build(model: str, seed: int) -> Pipeline:
    if model == "logistic":
        return make_pipeline(StandardScaler(), make_logistic(class_weight=None))
    if model == "hist_gbm":
        return make_pipeline(
            HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=200, max_leaf_nodes=15, random_state=seed
            )
        )
    raise ValueError(f"unknown model {model!r}")


def fit_scores(
    model: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    weight: np.ndarray | None,
    X_eval: Sequence[pd.DataFrame],
    seed: int = 0,
) -> list[np.ndarray]:
    """Scores of a model fitted with optional sample weights."""
    pipe = _build(model, seed)
    fit_params = {}
    if weight is not None:
        # Rescaled to mean one so that the effective penalty is unchanged.
        fit_params[f"{pipe.steps[-1][0]}__sample_weight"] = weight / weight.mean()
    pipe.fit(X_train, y_train, **fit_params)
    return [pipe.predict_proba(X)[:, 1] for X in X_eval]


def best_global_cutoff(
    y: np.ndarray, p: np.ndarray, costs: pd.DataFrame, grid: int = 201
) -> float:
    """Single PD cut-off with the highest realized profit."""
    cuts = np.linspace(0.0, 1.0, grid)
    profit = [realized_profit(y, p < c, costs).sum() for c in cuts]
    return float(cuts[int(np.argmax(profit))])


def strategy_weights(
    strategy: str, y: np.ndarray, costs: pd.DataFrame
) -> np.ndarray | None:
    """Training weights of a strategy; None for the unweighted ones."""
    y = np.asarray(y)
    if strategy in ("applicant_cutoff", "global_cutoff"):
        return None
    if strategy == "example_weight":
        return misclassification_cost(y, costs)
    if strategy == "class_weight":
        cost = misclassification_cost(y, costs)
        bad, good = cost[y == 1].mean(), cost[y == 0].mean()
        return np.where(y == 1, bad, good)
    if strategy == "balanced":
        rate = y.mean()
        return np.where(y == 1, 0.5 / rate, 0.5 / (1.0 - rate))
    raise ValueError(f"unknown strategy {strategy!r}")


@dataclass
class CostSensitiveResult:
    summary: pd.DataFrame
    differences: pd.DataFrame


def cost_sensitive_study(
    df: pd.DataFrame,
    models: Sequence[str] = ("logistic", "hist_gbm"),
    strategies: Sequence[str] = STRATEGIES,
    n_boot: int = 500,
    level: float = 0.95,
    seed: int = 0,
    costs: pd.DataFrame | None = None,
) -> CostSensitiveResult:
    """Realized profit, decisions and calibration of each strategy.

    The data are split 60/20/20; the validation sample is used only to pick
    the global cut-off. ``differences`` gives the profit per applicant of each
    strategy minus ``applicant_cutoff`` of the same model, with a paired
    bootstrap interval over test applicants. ``costs`` defaults to
    :func:`applicant_costs`.
    """
    costs = applicant_costs(df) if costs is None else costs
    X, y_series = build_xy(df)
    X = X[FEATURE_COLUMNS]
    y = y_series.to_numpy()
    idx = np.arange(len(df))
    rest, test = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    train, valid = train_test_split(
        rest, test_size=0.25, stratify=y[rest], random_state=seed
    )
    c_train, c_valid, c_test = costs.iloc[train], costs.iloc[valid], costs.iloc[test]
    y_train, y_valid, y_test = y[train], y[valid], y[test]
    rng = np.random.default_rng(seed)
    boot = [rng.integers(0, len(test), len(test)) for _ in range(n_boot)]
    alpha = (1.0 - level) / 2.0
    rows, diffs = [], []
    for model in models:
        profits: dict[str, np.ndarray] = {}
        approvals: dict[str, np.ndarray] = {}
        for strategy in strategies:
            weight = strategy_weights(strategy, y_train, c_train)
            p_valid, p_test = fit_scores(
                model,
                X.iloc[train],
                y_train,
                weight,
                [X.iloc[valid], X.iloc[test]],
                seed,
            )
            if strategy == "applicant_cutoff":
                approve = p_test < breakeven(c_test)
                cutoff = float("nan")
            elif strategy == "global_cutoff":
                cutoff = best_global_cutoff(y_valid, p_valid, c_valid)
                approve = p_test < cutoff
            else:
                cutoff = 0.5
                approve = p_test < cutoff
            profit = realized_profit(y_test, approve, c_test)
            profits[strategy] = profit
            approvals[strategy] = approve
            rows.append(
                {
                    "model": model,
                    "strategy": strategy,
                    "cutoff": cutoff,
                    "profit_per_applicant": float(profit.mean()),
                    "approval_rate": float(approve.mean()),
                    "bad_rate_approved": float(y_test[approve].mean())
                    if approve.any()
                    else float("nan"),
                    "auc": float(roc_auc_score(y_test, p_test)),
                    "mean_score": float(p_test.mean()),
                    "default_rate": float(y_test.mean()),
                    "ece": expected_calibration_error(y_test, p_test),
                }
            )
        if "applicant_cutoff" not in profits:
            continue
        ref = profits["applicant_cutoff"]
        for strategy, profit in profits.items():
            if strategy == "applicant_cutoff":
                continue
            delta = profit - ref
            draws = np.array([delta[b].mean() for b in boot])
            lo, hi = np.quantile(draws, [alpha, 1.0 - alpha])
            diffs.append(
                {
                    "model": model,
                    "strategy": strategy,
                    "profit_difference": float(delta.mean()),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "decisions_changed": float(
                        np.mean(approvals[strategy] != approvals["applicant_cutoff"])
                    ),
                }
            )
    return CostSensitiveResult(pd.DataFrame(rows), pd.DataFrame(diffs))
