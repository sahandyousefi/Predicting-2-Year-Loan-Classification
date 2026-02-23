"""Label noise: sensitivity of the model and detection of suspect labels.

Training labels are corrupted under three mechanisms and the model is
evaluated on clean test labels:

* ``symmetric``: every label is flipped with probability :math:`\\rho`.
* ``missed_default``: only defaults are lost, :math:`P(\\tilde y = 0 \\mid y = 1)
  = \\rho`, as when a delinquency is not reported to the bureau.
* ``feature``: the flip probability is :math:`\\sigma(a + s z)`, where
  :math:`z` is the normal score of one input and :math:`a` is solved so that
  the mean equals :math:`\\rho`.

Under the first two the noisy class probability is an increasing function of
the clean one, :math:`\\tilde p(x) = \\rho_0 + (1 - \\rho_0 - \\rho_1) p(x)`, so
ranking survives and calibration can be restored when the flip rates are
known. Feature-dependent noise has no such guarantee.

Suspect labels are found by confident learning (Northcutt et al., 2021):
out-of-fold probabilities are compared with per-class thresholds, the mean
probability of each class among rows given that label.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from credit_risk.evaluation.calibration import expected_calibration_error
from credit_risk.evaluation.missing_data import missing_probability
from credit_risk.features.engineering import (
    FEATURE_COLUMNS,
    TARGET,
    add_engineered_features,
)
from credit_risk.models.linear import make_logistic

MECHANISMS = ("symmetric", "missed_default", "feature")


def flip_labels(
    df: pd.DataFrame,
    y: np.ndarray,
    rate: float,
    mechanism: str = "symmetric",
    driver: str = "age",
    strength: float = -2.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Noisy copy of ``y`` and the mask of flipped rows.

    Parameters
    ----------
    rate
        Flip probability :math:`\\rho`; for ``missed_default`` it applies to
        defaults only.
    driver, strength
        Input and slope on its normal score for ``feature`` noise. A negative
        slope makes labels of low values of the driver less reliable.
    """
    if mechanism not in MECHANISMS:
        raise ValueError(f"mechanism must be one of {MECHANISMS}")
    y = np.asarray(y, dtype=int)
    if rate == 0:
        return y.copy(), np.zeros(len(y), dtype=bool)
    if not 0 < rate < 0.5:
        raise ValueError("rate must be in [0, 0.5)")
    rng = np.random.default_rng(seed)
    if mechanism == "symmetric":
        prob = np.full(len(y), rate)
    elif mechanism == "missed_default":
        prob = np.where(y == 1, rate, 0.0)
    else:
        z = norm.ppf(rankdata(df[driver]) / (len(df) + 1))
        prob = missing_probability(z, rate, strength)
    flipped = rng.random(len(y)) < prob
    return np.where(flipped, 1 - y, y), flipped


def flip_rates(mechanism: str, rate: float) -> tuple[float, float] | None:
    """Known :math:`(\\rho_0, \\rho_1)` of a class-conditional mechanism."""
    if mechanism == "symmetric":
        return rate, rate
    if mechanism == "missed_default":
        return 0.0, rate
    return None


def correct_pd(p_noisy: np.ndarray, rho0: float, rho1: float) -> np.ndarray:
    """Invert :math:`\\tilde p = \\rho_0 + (1 - \\rho_0 - \\rho_1) p`, clipped."""
    if rho0 + rho1 >= 1:
        raise ValueError("rho0 + rho1 must be below 1")
    p = (np.asarray(p_noisy, dtype=float) - rho0) / (1.0 - rho0 - rho1)
    return np.clip(p, 1e-6, 1 - 1e-6)


def _engineer(X: pd.DataFrame) -> pd.DataFrame:
    return add_engineered_features(X)[FEATURE_COLUMNS]


def build_model() -> Pipeline:
    """Unweighted logistic model on standardized engineered features."""
    return make_pipeline(
        FunctionTransformer(_engineer),
        StandardScaler(),
        make_logistic(C=1.0, l1_ratio=0.0, class_weight=None),
    )


def _coef(model: Pipeline) -> np.ndarray:
    return model[-1].coef_.ravel()


def label_noise_study(
    df: pd.DataFrame,
    rates: Sequence[float] = (0.0, 0.05, 0.1, 0.2),
    mechanisms: Sequence[str] = MECHANISMS,
    driver: str = "age",
    strength: float = -2.0,
    repeats: int = 3,
    test_size: float = 0.3,
    seed: int = 0,
) -> pd.DataFrame:
    """Metrics on clean test labels of models fitted on noisy labels.

    ``coef_shift`` is :math:`\\lVert\\hat\\beta - \\hat\\beta_0\\rVert /
    \\lVert\\hat\\beta_0\\rVert` on standardized features, where
    :math:`\\hat\\beta_0` is fitted on clean labels of the same split, and
    ``driver_coef_ratio`` the ratio of the coefficients of ``log_<driver>``
    or ``<driver>``. ``ece_corrected`` applies :func:`correct_pd` with the
    true flip rates and is missing for feature-dependent noise.
    """
    driver_feature = f"log_{driver}" if f"log_{driver}" in FEATURE_COLUMNS else driver
    j = FEATURE_COLUMNS.index(driver_feature)
    rows = []
    for r in range(repeats):
        train, test = train_test_split(
            df, test_size=test_size, stratify=df[TARGET], random_state=seed + r
        )
        y_tr, y_te = train[TARGET].to_numpy(int), test[TARGET].to_numpy(int)
        beta0 = _coef(build_model().fit(train, y_tr))
        for m_i, mechanism in enumerate(mechanisms):
            for rate in rates:
                draw = seed + 1000 * (r + 1) + 100 * m_i
                y_noisy, flipped = flip_labels(
                    train, y_tr, rate, mechanism, driver, strength, seed=draw
                )
                model = build_model().fit(train, y_noisy)
                p = model.predict_proba(test)[:, 1]
                beta = _coef(model)
                known = flip_rates(mechanism, rate)
                ece_corrected = (
                    expected_calibration_error(y_te, correct_pd(p, *known))
                    if known is not None
                    else np.nan
                )
                rows.append(
                    {
                        "repeat": r,
                        "mechanism": mechanism,
                        "rate": rate,
                        "flipped": float(flipped.mean()),
                        "roc_auc": float(roc_auc_score(y_te, p)),
                        "brier": float(brier_score_loss(y_te, p)),
                        "ece": float(expected_calibration_error(y_te, p)),
                        "ece_corrected": float(ece_corrected),
                        "mean_pd_gap": float(p.mean() - y_te.mean()),
                        "coef_shift": float(
                            np.linalg.norm(beta - beta0) / np.linalg.norm(beta0)
                        ),
                        "norm_ratio": float(
                            np.linalg.norm(beta) / np.linalg.norm(beta0)
                        ),
                        "driver_coef_ratio": float(beta[j] / beta0[j]),
                    }
                )
    runs = pd.DataFrame(rows)
    keys = ["mechanism", "rate"]
    return runs.drop(columns="repeat").groupby(keys, sort=False).mean().reset_index()


def suspect_labels(
    df: pd.DataFrame, y: np.ndarray, folds: int = 5, seed: int = 0
) -> pd.DataFrame:
    """Out-of-fold probabilities and confident learning flags.

    A row labelled :math:`i` is flagged when the out-of-fold probability of
    the other class :math:`j` reaches :math:`t_j`, the mean probability of
    class :math:`j` among rows labelled :math:`j`. ``self_confidence`` is the
    probability given to the observed label; low values rank first.
    """
    y = np.asarray(y, dtype=int)
    p = np.zeros(len(y))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, te in cv.split(df, y):
        model = build_model().fit(df.iloc[tr], y[tr])
        p[te] = model.predict_proba(df.iloc[te])[:, 1]
    t1, t0 = p[y == 1].mean(), (1 - p[y == 0]).mean()
    flag = np.where(y == 0, p >= t1, 1 - p >= t0)
    return pd.DataFrame(
        {
            "label": y,
            "pd_oof": p,
            "self_confidence": np.where(y == 1, p, 1 - p),
            "suspect": flag,
        },
        index=df.index,
    )


def detection_study(
    df: pd.DataFrame,
    rates: Sequence[float] = (0.02, 0.05, 0.1),
    mechanisms: Sequence[str] = MECHANISMS,
    driver: str = "age",
    strength: float = -2.0,
    folds: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """How well suspect labels recover the flipped rows.

    ``precision`` and ``recall`` refer to the confident learning flags,
    ``precision_at_k`` to the :math:`k` lowest self-confidences with
    :math:`k` the number of flips, and ``ranking_auc`` to the AUC of
    :math:`1 - \\text{self-confidence}` for separating flipped from intact
    rows. ``flip_share`` is the precision of a random choice.
    """
    y = df[TARGET].to_numpy(int)
    rows = []
    for m_i, mechanism in enumerate(mechanisms):
        for rate in rates:
            y_noisy, flipped = flip_labels(
                df, y, rate, mechanism, driver, strength, seed=seed + 100 * m_i
            )
            s = suspect_labels(df, y_noisy, folds, seed)
            k = int(flipped.sum())
            top = np.argsort(s["self_confidence"].to_numpy(), kind="stable")[:k]
            flagged = s["suspect"].to_numpy()
            hits = (flagged & flipped).sum()
            rows.append(
                {
                    "mechanism": mechanism,
                    "rate": rate,
                    "n_flipped": k,
                    "flip_share": k / len(y),
                    "n_flagged": int(flagged.sum()),
                    "precision": float(hits / max(flagged.sum(), 1)),
                    "recall": float(hits / max(k, 1)),
                    "precision_at_k": float(flipped[top].mean()) if k else np.nan,
                    "ranking_auc": float(
                        roc_auc_score(flipped, 1 - s["self_confidence"])
                    ),
                }
            )
    return pd.DataFrame(rows)
