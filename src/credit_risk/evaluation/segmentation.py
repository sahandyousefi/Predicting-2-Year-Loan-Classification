"""Segmentation analysis for thin-file and established borrowers.

Borrowers with few open credit lines have little history from which a
bureau-style model can learn, and lenders often ask whether they deserve a
model of their own. Three designs are compared on the same test sample:

* ``pooled``: one logistic regression on all borrowers;
* ``interaction``: one logistic regression with a segment indicator ``s``
  and its interaction with every standardized input,
  :math:`\\mathrm{logit}\\,p = \\beta_0 + \\gamma s + z^\\top\\beta +
  s\\,z^\\top\\delta`;
* ``separate``: one logistic regression per segment, each with its own
  scaling.

The interaction model can represent the separate models exactly up to the
shared regularization, but it keeps one fitting and one calibration
process. Within each segment, the AUC of the interaction and separate models
is compared with the pooled model by the paired DeLong test, and calibration
is judged by the ratio of observed to expected defaults, the expected
calibration error and the Hosmer-Lemeshow test. Separate models pay for
their flexibility with fewer events per parameter in the small segment,
which the size table reports.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.evaluation.calibration import (
    expected_calibration_error,
    hosmer_lemeshow,
)
from credit_risk.evaluation.delong import delong_test
from credit_risk.features.engineering import (
    TARGET,
    add_engineered_features,
    build_xy,
)
from credit_risk.models.linear import make_logistic

THIN = "thin_file"
ESTABLISHED = "established"
SEGMENTS = (THIN, ESTABLISHED)
APPROACHES = ("pooled", "interaction", "separate")
_LABEL_STREAM = 223

# Standardized drivers of the synthetic outcome. ``_DELTA`` is the change in
# the thin-file coefficients per unit of heterogeneity: utilization and income
# carry more weight and the short delinquency record carries less.
_DRIVERS = ("rev_util", "late_severity", "log_monthly_inc", "age", "log_debt_ratio")
_BETA = np.array([0.8, 0.9, -0.4, -0.35, 0.2])
_DELTA = np.array([0.6, -0.6, -0.3, 0.0, 0.0])


def thin_file_segment(df: pd.DataFrame, max_open_credit: int = 5) -> np.ndarray:
    """Segment label per row: thin file if ``open_credit <= max_open_credit``."""
    if "open_credit" not in df.columns:
        raise ValueError("'open_credit' column is required")
    thin = df["open_credit"].to_numpy() <= max_open_credit
    return np.where(thin, THIN, ESTABLISHED)


def make_segmented_synthetic(
    n: int = 20000,
    heterogeneity: float = 0.0,
    base_rate: float = 0.2,
    max_open_credit: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic sample whose risk drivers differ by segment.

    Attributes come from :func:`make_synthetic`; the outcome is redrawn from a
    logistic model on standardized drivers in which thin-file borrowers have
    coefficients ``beta + heterogeneity * delta``. With ``heterogeneity = 0``
    the pooled model is correctly specified up to the choice of inputs.
    """
    df = make_synthetic(SyntheticSpec(n=n, seed=seed))
    fe = add_engineered_features(df)
    drivers = fe[list(_DRIVERS)].to_numpy(dtype=float)
    z = (drivers - drivers.mean(axis=0)) / drivers.std(axis=0)
    thin = thin_file_segment(df, max_open_credit) == THIN
    score = z @ _BETA + thin * (heterogeneity * (z @ _DELTA))
    intercept = brentq(lambda b: expit(score + b).mean() - base_rate, -20, 20)
    rng = np.random.default_rng([seed, _LABEL_STREAM])
    out = df.copy()
    out[TARGET] = (rng.uniform(size=n) < expit(score + intercept)).astype(int)
    return out


def _logistic(C: float, seed: int):
    # Unweighted fits keep the PDs on the scale of the observed default rate,
    # which the calibration comparison needs.
    return make_logistic(C=C, class_weight=None, random_state=seed)


def _interaction_design(z: np.ndarray, thin: np.ndarray) -> np.ndarray:
    s = thin.astype(float)[:, None]
    return np.hstack([z, s, z * s])


def segment_predictions(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    seg_train: np.ndarray,
    X_test: pd.DataFrame,
    seg_test: np.ndarray,
    C: float = 1.0,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Test PDs of the pooled, interaction and separate designs."""
    y_train = np.asarray(y_train, dtype=int)
    scaler = StandardScaler().fit(X_train)
    z_tr, z_te = scaler.transform(X_train), scaler.transform(X_test)
    thin_tr, thin_te = seg_train == THIN, seg_test == THIN

    pooled = _logistic(C, seed).fit(z_tr, y_train)
    inter = _logistic(C, seed).fit(_interaction_design(z_tr, thin_tr), y_train)
    preds = {
        "pooled": pooled.predict_proba(z_te)[:, 1],
        "interaction": inter.predict_proba(_interaction_design(z_te, thin_te))[:, 1],
    }
    separate = np.empty(len(X_test))
    for segment in SEGMENTS:
        tr, te = seg_train == segment, seg_test == segment
        if np.unique(y_train[tr]).size < 2:
            raise ValueError(f"segment '{segment}' needs both outcomes to fit")
        if not te.any():
            continue
        sc = StandardScaler().fit(X_train[tr])
        model = _logistic(C, seed).fit(sc.transform(X_train[tr]), y_train[tr])
        separate[te] = model.predict_proba(sc.transform(X_test[te]))[:, 1]
    preds["separate"] = separate
    return preds


def _calibration(y: np.ndarray, p: np.ndarray, n_bins: int) -> dict[str, float]:
    _, hl_p = hosmer_lemeshow(y, p, n_bins)
    return {
        "default_rate": float(y.mean()),
        "mean_pd": float(p.mean()),
        "obs_exp": float(y.sum() / p.sum()),
        "ece": expected_calibration_error(y, p, n_bins),
        "hl_pvalue": hl_p,
        "brier": float(brier_score_loss(y, p)),
    }


def segment_report(
    y: np.ndarray,
    segments: np.ndarray,
    preds: dict[str, np.ndarray],
    reference: str = "pooled",
    alpha: float = 0.05,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Discrimination and calibration of each design within each segment.

    ``auc_diff`` is the AUC of the design minus that of ``reference`` on the
    same borrowers, with the DeLong p-value and confidence interval.
    """
    y = np.asarray(y, dtype=int)
    rows = []
    for segment in (*SEGMENTS, "all"):
        mask = np.ones(len(y), bool) if segment == "all" else segments == segment
        ys = y[mask]
        if np.unique(ys).size < 2:
            raise ValueError(f"segment '{segment}' has a single outcome in the test")
        for name, p in preds.items():
            ps = p[mask]
            row = {
                "segment": segment,
                "approach": name,
                "n": int(mask.sum()),
                "defaults": int(ys.sum()),
                "roc_auc": float(roc_auc_score(ys, ps)),
            }
            if name == reference:
                row.update(auc_diff=0.0, diff_low=0.0, diff_high=0.0, p_value=np.nan)
            else:
                d = delong_test(ys, ps, preds[reference][mask], alpha=alpha)
                row.update(
                    auc_diff=d.diff,
                    diff_low=d.ci_low,
                    diff_high=d.ci_high,
                    p_value=d.p_value,
                )
            row.update(_calibration(ys, ps, n_bins))
            rows.append(row)
    return pd.DataFrame(rows)


def segment_sizes(
    y_train: np.ndarray, seg_train: np.ndarray, n_features: int
) -> pd.DataFrame:
    """Training size and events per parameter of each design.

    Events are the rarer outcome, the usual basis of the events per variable
    rule for logistic regression.
    """
    y_train = np.asarray(y_train, dtype=int)
    rows = []
    for name, mask, k in (
        ("pooled", np.ones(len(y_train), bool), n_features + 1),
        ("interaction", np.ones(len(y_train), bool), 2 * n_features + 2),
        *((f"separate:{s}", seg_train == s, n_features + 1) for s in SEGMENTS),
    ):
        ys = y_train[mask]
        events = int(min(ys.sum(), len(ys) - ys.sum()))
        rows.append(
            {
                "model": name,
                "n_train": int(mask.sum()),
                "defaults": int(ys.sum()),
                "parameters": k,
                "events_per_parameter": events / k,
            }
        )
    return pd.DataFrame(rows)


@dataclass
class SegmentationResult:
    report: pd.DataFrame
    sizes: pd.DataFrame
    thin_share: float


def segmentation_analysis(
    df: pd.DataFrame,
    max_open_credit: int = 5,
    test_size: float = 0.3,
    C: float = 1.0,
    alpha: float = 0.05,
    seed: int = 0,
) -> SegmentationResult:
    """Fit the three designs on a stratified split and compare them by segment.

    The split is stratified on segment and outcome together so that the thin
    segment keeps its default rate in both samples.
    """
    X, y = build_xy(df)
    seg = thin_file_segment(df, max_open_credit)
    strata = pd.Series(seg, index=X.index) + "_" + y.astype(str)
    X_tr, X_te, y_tr, y_te, s_tr, s_te = train_test_split(
        X, y, seg, test_size=test_size, stratify=strata, random_state=seed
    )
    preds = segment_predictions(X_tr, y_tr, s_tr, X_te, s_te, C=C, seed=seed)
    report = segment_report(y_te.to_numpy(), s_te, preds, alpha=alpha)
    sizes = segment_sizes(y_tr.to_numpy(), s_tr, X.shape[1])
    return SegmentationResult(report, sizes, float(np.mean(seg == THIN)))
