"""Missing data study: missingness mechanisms against imputation strategies.

Missing values are injected into chosen raw inputs under three mechanisms
(Rubin, 1976):

* MCAR: each value is missing with the same probability.
* MAR: the probability depends on an always observed input (age by default).
* MNAR: the probability depends on the value itself (self-masking).

For MAR and MNAR the probability of a missing value is
:math:`\\sigma(a + s z)`, where :math:`z` is the normal score of the driver's
rank and the intercept :math:`a` is solved so that the average equals the
requested rate. The same mechanism is applied to the training and the test
sample, and every strategy is evaluated on the same draws.

Raw inputs are imputed before the engineered features are derived, so ratios
and logarithms are computed from imputed inputs rather than imputed
themselves. Gradient boosting can also take the missing values as they are.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm, rankdata
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from credit_risk.evaluation.calibration import expected_calibration_error
from credit_risk.features.engineering import (
    FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    TARGET,
    add_engineered_features,
)
from credit_risk.models.linear import make_logistic

try:
    from sklearn.impute import IterativeImputer
except ImportError:  # experimental before scikit-learn 1.10
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

MECHANISMS = ("mcar", "mar", "mnar")
STRATEGIES = ("median", "median_indicator", "iterative", "gbm_native")
DEFAULT_COLUMNS = ("rev_util", "monthly_inc", "late_30_59")


def _normal_scores(x: pd.Series) -> np.ndarray:
    return norm.ppf(rankdata(x) / (len(x) + 1))


def missing_probability(z: np.ndarray, rate: float, strength: float) -> np.ndarray:
    """Probabilities :math:`\\sigma(a + s z)` with mean ``rate``."""
    if not 0 < rate < 1:
        raise ValueError("rate must be in (0, 1)")
    a = brentq(lambda c: expit(c + strength * z).mean() - rate, -50, 50)
    return expit(a + strength * z)


def inject_missing(
    df: pd.DataFrame,
    columns: Sequence[str] = DEFAULT_COLUMNS,
    rate: float = 0.3,
    mechanism: str = "mcar",
    strength: float = 2.0,
    driver: str = "age",
    seed: int = 0,
) -> pd.DataFrame:
    """Copy of ``df`` with values of ``columns`` set to missing.

    ``strength`` is the slope :math:`s` on the driver's normal score; a
    positive value makes high values more often missing.
    """
    if mechanism not in MECHANISMS:
        raise ValueError(f"mechanism must be one of {MECHANISMS}")
    if mechanism == "mar" and driver in columns:
        raise ValueError("the MAR driver must not be one of the masked columns")
    rng = np.random.default_rng(seed)
    out = df.copy()
    for col in columns:
        if mechanism == "mcar":
            prob = np.full(len(df), rate)
        else:
            source = df[driver] if mechanism == "mar" else df[col]
            prob = missing_probability(_normal_scores(source), rate, strength)
        out[col] = out[col].astype(float).mask(rng.random(len(df)) < prob)
    return out


class ImputeThenEngineer(BaseEstimator, TransformerMixin):
    """Impute raw inputs, then derive the engineered features.

    Parameters
    ----------
    method
        ``"median"`` or ``"iterative"`` (chained equations with Bayesian
        ridge regressions, the mean of the posterior as the imputed value).
    indicator
        Append a 0/1 column for each raw input with missing values in the
        training data.
    """

    def __init__(
        self, method: str = "median", indicator: bool = False, seed: int = 0
    ) -> None:
        self.method = method
        self.indicator = indicator
        self.seed = seed

    def fit(self, X: pd.DataFrame, y=None) -> ImputeThenEngineer:
        raw = X[REQUIRED_COLUMNS]
        if self.method == "median":
            self.imputer_ = SimpleImputer(strategy="median")
        elif self.method == "iterative":
            self.imputer_ = IterativeImputer(max_iter=10, random_state=self.seed)
        else:
            raise ValueError("method must be 'median' or 'iterative'")
        self.imputer_.fit(raw)
        self.flagged_ = [c for c in REQUIRED_COLUMNS if raw[c].isna().any()]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        raw = X[REQUIRED_COLUMNS]
        filled = pd.DataFrame(
            self.imputer_.transform(raw), columns=REQUIRED_COLUMNS, index=X.index
        )
        out = add_engineered_features(filled)[FEATURE_COLUMNS]
        if self.indicator:
            flags = raw[self.flagged_].isna().astype(float).add_suffix("_missing")
            out = pd.concat([out, flags], axis=1)
        return out


def _engineer(X: pd.DataFrame) -> pd.DataFrame:
    return add_engineered_features(X)[FEATURE_COLUMNS]


def _logistic() -> Pipeline:
    return make_pipeline(
        StandardScaler(), make_logistic(C=1.0, l1_ratio=0.0, class_weight=None)
    )


def build_strategy(name: str, seed: int = 0) -> Pipeline:
    """Model pipeline on raw inputs for one strategy."""
    if name == "median":
        return Pipeline([("prep", ImputeThenEngineer("median")), ("m", _logistic())])
    if name == "median_indicator":
        prep = ImputeThenEngineer("median", indicator=True)
        return Pipeline([("prep", prep), ("m", _logistic())])
    if name == "iterative":
        prep = ImputeThenEngineer("iterative", seed=seed)
        return Pipeline([("prep", prep), ("m", _logistic())])
    if name == "gbm_native":
        gbm = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=15, random_state=seed
        )
        return Pipeline([("prep", FunctionTransformer(_engineer)), ("m", gbm)])
    raise ValueError(f"strategy must be one of {STRATEGIES}")


def _scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": float(expected_calibration_error(y, p)),
    }


def missing_data_study(
    df: pd.DataFrame,
    columns: Sequence[str] = DEFAULT_COLUMNS,
    rate: float = 0.3,
    strength: float = 2.0,
    mechanisms: Sequence[str] = MECHANISMS,
    strategies: Sequence[str] = STRATEGIES,
    repeats: int = 3,
    test_size: float = 0.3,
    seed: int = 0,
) -> pd.DataFrame:
    """AUC, Brier score and ECE of each strategy under each mechanism.

    Each repeat draws a new stratified split and new missing values. The
    reference is the same model family fitted on complete data on the same
    split: the logistic model for the imputation strategies, gradient
    boosting for native handling. ``auc_loss`` is the reference AUC minus the
    strategy's AUC, averaged over repeats with its standard error.
    """
    rows = []
    for r in range(repeats):
        train, test = train_test_split(
            df, test_size=test_size, stratify=df[TARGET], random_state=seed + r
        )
        y_tr, y_te = train[TARGET].to_numpy(int), test[TARGET].to_numpy(int)
        reference = {}
        for family, name in (("logistic", "median"), ("gbm", "gbm_native")):
            model = build_strategy(name, seed).fit(train, y_tr)
            reference[family] = roc_auc_score(y_te, model.predict_proba(test)[:, 1])
        for m_i, mechanism in enumerate(mechanisms):
            draw = seed + 1000 * (r + 1) + m_i
            masked_tr = inject_missing(
                train, columns, rate, mechanism, strength, seed=draw
            )
            masked_te = inject_missing(
                test, columns, rate, mechanism, strength, seed=draw + 500
            )
            for name in strategies:
                model = build_strategy(name, seed).fit(masked_tr, y_tr)
                scores = _scores(y_te, model.predict_proba(masked_te)[:, 1])
                family = "gbm" if name == "gbm_native" else "logistic"
                rows.append(
                    {
                        "repeat": r,
                        "mechanism": mechanism,
                        "strategy": name,
                        **scores,
                        "auc_loss": reference[family] - scores["roc_auc"],
                    }
                )
    runs = pd.DataFrame(rows)
    grouped = runs.groupby(["mechanism", "strategy"], sort=False)
    table = grouped[["roc_auc", "brier", "ece", "auc_loss"]].mean()
    table["auc_loss_se"] = grouped["auc_loss"].std(ddof=1) / np.sqrt(repeats)
    return table.reset_index()
