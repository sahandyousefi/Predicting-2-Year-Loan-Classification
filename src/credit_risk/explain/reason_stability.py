"""Stability of adverse action reason codes.

A reason code is only defensible if it does not change when nothing material
about the applicant or the model has changed. Two sources of variation are
measured here:

* input perturbation: continuous attributes are rescaled by small
  multiplicative noise, which mimics rounding and reporting noise in income,
  utilization and debt ratio, and the reasons are recomputed with the same
  model;
* model refit: the model is refitted on bootstrap resamples of the training
  data and the reasons for a fixed set of applicants are recomputed.

Agreement is reported as the share of applicants whose first reason is
unchanged, the mean Jaccard index of the reason sets and the share with an
identical ordered list. Instability concentrates where the two largest group
contributions are close, so agreement is also reported by the gap between
them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from credit_risk.explain.reason_codes import (
    ReasonCode,
    group_attributions,
    reason_codes,
)
from credit_risk.explain.shap_explain import explain
from credit_risk.features.engineering import FEATURE_COLUMNS, add_engineered_features

# Integer counts and age are left untouched: noise on them is not plausible.
CONTINUOUS_INPUTS = ("rev_util", "debt_ratio", "monthly_inc")


def _codes(reasons: Sequence[ReasonCode]) -> list[str]:
    return [r.code for r in reasons]


def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    """Jaccard index of two reason sets; two empty sets agree fully."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def agreement(
    reference: Sequence[Sequence[ReasonCode]],
    other: Sequence[Sequence[ReasonCode]],
) -> pd.DataFrame:
    """Row-level agreement between two reason lists for the same applicants."""
    if len(reference) != len(other):
        raise ValueError("reason lists must cover the same applicants")
    rows = []
    for ref, alt in zip(reference, other):
        a, b = _codes(ref), _codes(alt)
        rows.append(
            {
                "top1_match": bool(a[:1] == b[:1]),
                "jaccard": jaccard(a, b),
                "exact_match": a == b,
            }
        )
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame) -> dict[str, float]:
    return {
        "top1_agreement": float(rows["top1_match"].mean()),
        "mean_jaccard": float(rows["jaccard"].mean()),
        "exact_agreement": float(rows["exact_match"].mean()),
    }


def contribution_gap(grouped: pd.DataFrame) -> pd.Series:
    """Difference between the largest and second largest positive contribution.

    Applicants with fewer than two positive groups get the largest
    contribution itself, since the first reason can only change by dropping
    out.
    """
    values = np.sort(grouped.clip(lower=0).to_numpy(), axis=1)[:, ::-1]
    second = values[:, 1] if values.shape[1] > 1 else np.zeros(len(values))
    return pd.Series(values[:, 0] - second, index=grouped.index, name="gap")


def perturb(
    raw: pd.DataFrame,
    noise: float,
    rng: np.random.Generator,
    columns: Sequence[str] = CONTINUOUS_INPUTS,
) -> pd.DataFrame:
    """Multiply each continuous input by ``exp(noise * z)`` with standard
    normal ``z``, so a 5% noise level moves a value by about 5%."""
    out = raw.copy()
    for col in columns:
        out[col] = out[col] * np.exp(noise * rng.standard_normal(len(out)))
    return out


def _features(raw: pd.DataFrame) -> pd.DataFrame:
    return add_engineered_features(raw)[FEATURE_COLUMNS]


def perturbation_stability(
    model,
    raw: pd.DataFrame,
    background: pd.DataFrame,
    noise: float = 0.05,
    n_repeats: int = 5,
    max_reasons: int = 4,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reason agreement under multiplicative noise on continuous inputs.

    Parameters
    ----------
    model
        Fitted model supported by :func:`credit_risk.explain.shap_explain.explain`.
    raw
        Applicants with the raw benchmark attributes.
    background
        Engineered feature matrix used as the attribution background.

    Returns
    -------
    summary, by_applicant
        One row per repeat with the agreement statistics, and the per-applicant
        agreement averaged over repeats together with the contribution gap.
    """
    rng = np.random.default_rng(seed)
    base_attr = explain(model, _features(raw), background)
    reference = reason_codes(base_attr, max_reasons=max_reasons)
    gap = contribution_gap(group_attributions(base_attr))

    summaries, frames = [], []
    for r in range(n_repeats):
        attr = explain(model, _features(perturb(raw, noise, rng)), background)
        rows = agreement(reference, reason_codes(attr, max_reasons=max_reasons))
        summaries.append({"repeat": r, **summarize(rows)})
        frames.append(rows.astype(float))
    by_applicant = sum(frames) / n_repeats
    by_applicant.index = raw.index
    by_applicant["gap"] = gap
    return pd.DataFrame(summaries), by_applicant


def refit_stability(
    fit: Callable[[pd.DataFrame, pd.Series], object],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    n_refits: int = 5,
    max_reasons: int = 4,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reason agreement across refits on bootstrap resamples.

    ``fit`` takes a feature matrix and labels and returns a fitted model. The
    reference is the fit on the full training set. Attributions always use the
    full training set as background, so only the model changes between refits.
    """
    rng = np.random.default_rng(seed)
    reference_attr = explain(fit(X_train, y_train), X_eval, X_train)
    reference = reason_codes(reference_attr, max_reasons=max_reasons)
    gap = contribution_gap(group_attributions(reference_attr))

    summaries, frames = [], []
    n = len(X_train)
    for r in range(n_refits):
        idx = rng.integers(0, n, n)
        model = fit(X_train.iloc[idx], y_train.iloc[idx])
        attr = explain(model, X_eval, X_train)
        rows = agreement(reference, reason_codes(attr, max_reasons=max_reasons))
        summaries.append({"refit": r, **summarize(rows)})
        frames.append(rows.astype(float))
    by_applicant = sum(frames) / n_refits
    by_applicant.index = X_eval.index
    by_applicant["gap"] = gap
    return pd.DataFrame(summaries), by_applicant


def agreement_by_gap(by_applicant: pd.DataFrame, n_bins: int = 3) -> pd.DataFrame:
    """Mean agreement within quantile bins of the contribution gap."""
    bins = pd.qcut(by_applicant["gap"], n_bins, duplicates="drop")
    table = by_applicant.groupby(bins, observed=True)[
        ["top1_match", "jaccard", "exact_match"]
    ].mean()
    table.insert(0, "n", by_applicant.groupby(bins, observed=True).size())
    table.index = table.index.astype(str)
    table.index.name = "gap_bin"
    return table.round(4)


def stability_study(
    df: pd.DataFrame,
    model_name: str = "logistic",
    noise_levels: Sequence[float] = (0.01, 0.05, 0.1),
    n_repeats: int = 5,
    n_refits: int = 5,
    n_eval: int = 500,
    seed: int = 0,
) -> pd.DataFrame:
    """Perturbation and refit agreement for one model family on one sample.

    The model is fitted on the first half of ``df`` and the reasons of up to
    ``n_eval`` applicants from the second half are compared.
    """
    from credit_risk.features.engineering import build_xy
    from credit_risk.models.registry import build_model

    half = len(df) // 2
    train, test = df.iloc[:half], df.iloc[half:].iloc[:n_eval]
    X_train, y_train = build_xy(train)
    X_eval, _ = build_xy(test)

    def fit(X: pd.DataFrame, y: pd.Series):
        return build_model(model_name).fit(X, y)

    model = fit(X_train, y_train)
    rows = []
    for noise in noise_levels:
        summary, _ = perturbation_stability(
            model, test, X_train, noise=noise, n_repeats=n_repeats, seed=seed
        )
        rows.append(
            {"source": f"noise {noise:g}", **summary.drop(columns="repeat").mean()}
        )
    summary, _ = refit_stability(
        fit, X_train, y_train, X_eval, n_refits=n_refits, seed=seed
    )
    rows.append({"source": "bootstrap refit", **summary.drop(columns="refit").mean()})
    table = pd.DataFrame(rows)
    table.insert(0, "model", model_name)
    return table.round(4)
