"""Predictive multiplicity: decisions that depend on an arbitrary model choice.

Many models fit the data almost equally well (Breiman, 2001). Let
:math:`\\mathcal{M}` be a set of candidate models fitted with different
hyperparameters and on bootstrap resamples of the training data, and
:math:`A(m)` the AUC of model :math:`m` on a validation sample. The
:math:`\\varepsilon`-Rashomon set is

.. math::

    \\mathcal{R}_\\varepsilon = \\{ m \\in \\mathcal{M} :
    A(m) \\ge \\max_{m'} A(m') - \\varepsilon \\}.

With decisions :math:`d_m(x) = 1\\{p_m(x) \\ge c\\}` at a PD cut-off
:math:`c` and the best model :math:`m_0` as the baseline, the measures of
Marx et al. (2020) on a test sample of size :math:`n` are

.. math::

    \\text{ambiguity} = \\frac{1}{n} \\sum_i
    \\max_{m \\in \\mathcal{R}_\\varepsilon} 1\\{d_m(x_i) \\ne d_{m_0}(x_i)\\},
    \\qquad
    \\text{discrepancy} = \\max_{m \\in \\mathcal{R}_\\varepsilon}
    \\frac{1}{n} \\sum_i 1\\{d_m(x_i) \\ne d_{m_0}(x_i)\\}.

Ambiguity is the share of applicants whose decision some equally good model
would reverse; discrepancy is the largest share any single such model would
reverse. The range :math:`\\max_m p_m(x) - \\min_m p_m(x)` over the set
describes the same effect on the PD scale.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.config import CostConfig
from credit_risk.evaluation.thresholds import breakeven_pd
from credit_risk.features.engineering import build_xy
from credit_risk.models.linear import make_logistic

DEFAULT_CONFIGS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("logistic", {"C": 0.01}),
    ("logistic", {"C": 0.1}),
    ("logistic", {"C": 1.0}),
    ("hist_gbm", {"learning_rate": 0.05, "max_leaf_nodes": 15}),
    ("hist_gbm", {"learning_rate": 0.1, "max_leaf_nodes": 31}),
)


@dataclass(frozen=True)
class Candidate:
    """One candidate model: a family, its parameters and a training resample.

    ``resample`` 0 is the training sample itself; larger values index
    bootstrap resamples of it.
    """

    family: str
    params: dict[str, Any] = field(default_factory=dict)
    resample: int = 0

    @property
    def label(self) -> str:
        params = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.family}({params})#{self.resample}"


def candidate_grid(
    configs: Sequence[tuple[str, dict[str, Any]]] = DEFAULT_CONFIGS,
    n_resamples: int = 5,
) -> list[Candidate]:
    """Every configuration on the training sample and ``n_resamples - 1``
    bootstrap resamples."""
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    return [
        Candidate(family, dict(params), r)
        for family, params in configs
        for r in range(n_resamples)
    ]


def build_candidate(candidate: Candidate, seed: int = 0) -> Pipeline:
    """Unfitted model of a candidate; logistic models are unweighted so that
    their PDs are comparable with a cut-off."""
    if candidate.family == "logistic":
        return make_pipeline(
            StandardScaler(),
            make_logistic(class_weight=None, random_state=seed, **candidate.params),
        )
    if candidate.family == "hist_gbm":
        params = {"max_iter": 200, "random_state": seed + candidate.resample}
        return make_pipeline(
            HistGradientBoostingClassifier(**{**params, **candidate.params})
        )
    raise ValueError(f"unknown family {candidate.family!r}")


def fit_candidates(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    y_valid: np.ndarray,
    X_test: pd.DataFrame,
    candidates: Sequence[Candidate],
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Validation AUC of each candidate and its PDs on the test sample.

    Returns
    -------
    auc : ndarray of shape (m,)
    pd_test : ndarray of shape (m, n_test)
    """
    n = len(X_train)
    auc = np.empty(len(candidates))
    pd_test = np.empty((len(candidates), len(X_test)))
    for j, candidate in enumerate(candidates):
        if candidate.resample == 0:
            idx = np.arange(n)
        else:
            rng = np.random.default_rng(seed + 7919 * candidate.resample)
            idx = rng.integers(0, n, n)
        model = build_candidate(candidate, seed)
        model.fit(X_train.iloc[idx], y_train[idx])
        auc[j] = roc_auc_score(y_valid, model.predict_proba(X_valid)[:, 1])
        pd_test[j] = model.predict_proba(X_test)[:, 1]
    return auc, pd_test


def rashomon_set(auc: np.ndarray, epsilon: float) -> np.ndarray:
    """Mask of candidates within ``epsilon`` of the best validation AUC."""
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    auc = np.asarray(auc, dtype=float)
    return auc >= auc.max() - epsilon - 1e-12


def multiplicity(
    pd_matrix: np.ndarray,
    members: np.ndarray,
    baseline: int,
    cutoff: float,
) -> dict[str, float]:
    """Ambiguity, discrepancy and PD ranges of a Rashomon set.

    Parameters
    ----------
    pd_matrix
        PDs of every candidate, shape (m, n).
    members
        Boolean mask of the Rashomon set; must contain ``baseline``.
    baseline
        Row of the reference model.
    cutoff
        Applicants with PD at or above the cut-off are declined.

    Notes
    -----
    The ``*_fixed_rate`` measures let every model decline the same share of
    applicants as the baseline, its highest PDs, so that they reflect
    disagreement in ranking alone and not in the level of the PDs.
    """
    members = np.asarray(members, dtype=bool)
    if not members[baseline]:
        raise ValueError("the baseline must belong to the Rashomon set")
    pds = np.asarray(pd_matrix, dtype=float)[members]
    decline = pds >= cutoff
    base = np.asarray(pd_matrix)[baseline] >= cutoff
    flips = decline != base
    k = int(base.sum())
    ranked = np.zeros_like(decline)
    if k:
        top = np.argsort(-pds, axis=1, kind="stable")[:, :k]
        np.put_along_axis(ranked, top, True, axis=1)
    rank_flips = ranked != base
    spread = pds.max(axis=0) - pds.min(axis=0)
    return {
        "set_size": int(members.sum()),
        "ambiguity": float(flips.any(axis=0).mean()),
        "discrepancy": float(flips.mean(axis=1).max()),
        "ambiguity_fixed_rate": float(rank_flips.any(axis=0).mean()),
        "discrepancy_fixed_rate": float(rank_flips.mean(axis=1).max()),
        "pd_range_median": float(np.median(spread)),
        "pd_range_p90": float(np.quantile(spread, 0.9)),
        "baseline_decline_rate": float(base.mean()),
        "decline_rate_min": float(decline.mean(axis=1).min()),
        "decline_rate_max": float(decline.mean(axis=1).max()),
    }


def ambiguity_by_band(
    pd_matrix: np.ndarray,
    members: np.ndarray,
    baseline: int,
    cutoff: float,
    edges: Sequence[float] = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0),
) -> pd.DataFrame:
    """Ambiguity and median PD range by band of the baseline PD."""
    pds = np.asarray(pd_matrix, dtype=float)
    p0 = pds[baseline]
    sub = pds[np.asarray(members, dtype=bool)]
    flips = ((sub >= cutoff) != (p0 >= cutoff)).any(axis=0)
    spread = sub.max(axis=0) - sub.min(axis=0)
    band = pd.cut(p0, np.asarray(edges), include_lowest=True, right=False)
    frame = pd.DataFrame({"band": band, "flip": flips, "spread": spread})
    out = frame.groupby("band", observed=True).agg(
        n=("flip", "size"),
        ambiguity=("flip", "mean"),
        pd_range_median=("spread", "median"),
    )
    out = out.reset_index()
    out["band"] = out["band"].astype(str)
    return out


@dataclass
class MultiplicityResult:
    candidates: pd.DataFrame
    by_epsilon: pd.DataFrame
    by_band: pd.DataFrame
    cutoff: float
    reference_epsilon: float


def multiplicity_study(
    df: pd.DataFrame,
    epsilons: Sequence[float] = (0.0, 0.0025, 0.005, 0.01, 0.02),
    configs: Sequence[tuple[str, dict[str, Any]]] = DEFAULT_CONFIGS,
    n_resamples: int = 5,
    cutoff: float | None = None,
    cost: CostConfig | None = None,
    reference_epsilon: float = 0.005,
    seed: int = 0,
) -> MultiplicityResult:
    """Rashomon sets at several tolerances on a 60/20/20 split.

    Membership is decided on the validation sample and the measures are
    computed on the test sample, so that the set is not chosen on the
    applicants it is evaluated on. The default cut-off is the break-even PD
    of ``cost``.
    """
    cutoff = breakeven_pd(cost or CostConfig()) if cutoff is None else cutoff
    X, y = build_xy(df)
    y_arr = y.to_numpy()
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y_arr, test_size=0.2, stratify=y_arr, random_state=seed
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=seed
    )
    candidates = candidate_grid(configs, n_resamples)
    auc, pd_test = fit_candidates(
        X_train, y_train, X_valid, y_valid, X_test, candidates, seed
    )
    baseline = int(np.argmax(auc))
    test_auc = [roc_auc_score(y_test, p) for p in pd_test]
    table = pd.DataFrame(
        {
            "model": [c.label for c in candidates],
            "family": [c.family for c in candidates],
            "resample": [c.resample for c in candidates],
            "valid_auc": auc,
            "test_auc": test_auc,
            "test_decline_rate": (pd_test >= cutoff).mean(axis=1),
        }
    )
    table["auc_gap"] = auc.max() - auc
    rows = []
    for eps in epsilons:
        members = rashomon_set(auc, eps)
        rows.append(
            {"epsilon": eps, **multiplicity(pd_test, members, baseline, cutoff)}
        )
    by_band = ambiguity_by_band(
        pd_test, rashomon_set(auc, reference_epsilon), baseline, cutoff
    )
    return MultiplicityResult(
        candidates=table.sort_values("auc_gap").reset_index(drop=True),
        by_epsilon=pd.DataFrame(rows),
        by_band=by_band,
        cutoff=float(cutoff),
        reference_epsilon=reference_epsilon,
    )
