"""Attribution of a change in mean PD between two samples to input groups.

With a fixed model :math:`f`, a reference sample :math:`A` and a current
sample :math:`B`, the change :math:`\\Delta = \\bar f(B) - \\bar f(A)` comes
only from the population. For a set :math:`S` of input groups, let

.. math::

    v(S) = \\frac{1}{m_A m_B} \\sum_{a \\in A} \\sum_{b \\in B}
    f(x_b^{S}, x_a^{\\bar S}),

the mean PD when the groups in :math:`S` take their values from the current
sample and the others from the reference sample, over all pairs of rows.
Then :math:`v(\\emptyset) = \\bar f(A)` and :math:`v(G) = \\bar f(B)`, and
the Shapley values of the groups,

.. math::

    \\phi_g = \\sum_{S \\subseteq G \\setminus \\{g\\}}
    \\frac{|S|!\\,(k - |S| - 1)!}{k!} [v(S \\cup \\{g\\}) - v(S)],

add up to :math:`\\Delta` exactly. Inputs inside a group keep their joint
distribution; dependence between groups is broken by the pairing, so
correlated inputs belong in the same group.

When :math:`m_A m_B` exceeds ``n_pairs``, the average over all pairs is
replaced by an average over ``n_pairs`` pairs drawn at random from the full
samples. The same pairs are used for every coalition, so sampling noise
largely cancels in the differences, and the contributions add up exactly to
the change estimated on those pairs; the change on the full samples is
reported next to it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from credit_risk.features.engineering import add_engineered_features

Predict = Callable[[pd.DataFrame], np.ndarray]

DEFAULT_GROUPS: dict[str, list[str]] = {
    "age": ["age"],
    "income and household": ["monthly_inc", "dependents"],
    "indebtedness": ["debt_ratio", "open_credit", "real_estate"],
    "utilization": ["rev_util"],
    "delinquency": ["late_30_59", "late_60_89", "late_90"],
}


def bundle_predict(bundle) -> Predict:
    """PD of raw applicant data under a model bundle."""

    def predict(raw: pd.DataFrame) -> np.ndarray:
        X = add_engineered_features(raw)[bundle.features]
        return bundle.model.predict_proba(X)[:, 1]

    return predict


def _pairs(
    n_a: int, n_b: int, n_pairs: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    if n_a * n_b <= n_pairs:
        return np.repeat(np.arange(n_a), n_b), np.tile(np.arange(n_b), n_a)
    return rng.integers(0, n_a, n_pairs), rng.integers(0, n_b, n_pairs)


def _coalition_value(
    predict: Predict,
    ref: pd.DataFrame,
    cur: pd.DataFrame,
    columns: Sequence[str],
) -> float:
    """Mean PD of ``ref`` rows with ``columns`` taken from aligned ``cur`` rows."""
    mixed = ref.copy()
    if columns:
        mixed[list(columns)] = cur[list(columns)].to_numpy()
    return float(np.mean(predict(mixed)))


def shapley_pd_change(
    predict: Predict,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    groups: Mapping[str, Sequence[str]] | None = None,
    n_pairs: int = 100_000,
    seed: int = 0,
) -> pd.DataFrame:
    """Shapley attribution of the change in mean PD to input groups.

    Parameters
    ----------
    predict
        PD as a function of raw inputs, for example :func:`bundle_predict`.
    reference, current
        Raw inputs of the two samples.
    groups
        Mapping from group name to columns; every column of the model must
        be in exactly one group. Defaults to :data:`DEFAULT_GROUPS`.
    n_pairs
        Largest number of row pairs; with fewer pairs in total, all are used
        and the attribution is exact. The cost is ``n_pairs`` predictions
        per coalition, and there are ``2 ** len(groups)`` coalitions.
    seed
        Seed of the pair draw.

    Returns
    -------
    pandas.DataFrame
        One row per group with ``contribution`` and ``share`` of the change,
        and a final ``total`` row. ``attrs`` holds the mean PDs on the
        pairs and on the full samples.
    """
    groups = {k: list(v) for k, v in (groups or DEFAULT_GROUPS).items()}
    columns = [c for cols in groups.values() for c in cols]
    if len(set(columns)) != len(columns):
        raise ValueError("a column appears in more than one group")
    missing = set(columns) - (set(reference.columns) & set(current.columns))
    if missing:
        raise ValueError(f"columns not in the samples: {sorted(missing)}")
    rng = np.random.default_rng(seed)
    a_idx, b_idx = _pairs(len(reference), len(current), n_pairs, rng)
    ref = reference.iloc[a_idx].reset_index(drop=True)
    cur = current.iloc[b_idx].reset_index(drop=True)
    names = list(groups)
    k = len(names)
    values: dict[frozenset[str], float] = {}
    for size in range(k + 1):
        for subset in combinations(names, size):
            cols = [c for g in subset for c in groups[g]]
            values[frozenset(subset)] = _coalition_value(predict, ref, cur, cols)

    rows = []
    for g in names:
        others = [n for n in names if n != g]
        phi = 0.0
        for size in range(k):
            weight = factorial(size) * factorial(k - size - 1) / factorial(k)
            for subset in combinations(others, size):
                s = frozenset(subset)
                phi += weight * (values[s | {g}] - values[s])
        rows.append({"group": g, "contribution": phi})
    table = pd.DataFrame(rows)
    delta = values[frozenset(names)] - values[frozenset()]
    table["share"] = table["contribution"] / delta if delta != 0 else np.nan
    table = table.sort_values("contribution", key=np.abs, ascending=False)
    total = pd.DataFrame([{"group": "total", "contribution": delta, "share": 1.0}])
    table = pd.concat([table, total], ignore_index=True)
    table.attrs = {
        "mean_pd_reference": values[frozenset()],
        "mean_pd_current": values[frozenset(names)],
        "mean_pd_reference_full": float(np.mean(predict(reference))),
        "mean_pd_current_full": float(np.mean(predict(current))),
    }
    return table
