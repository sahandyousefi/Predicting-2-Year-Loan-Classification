"""Reproducibility check for model training.

A validator should be able to rebuild a model from its data, configuration
and seed and obtain the same model. The check below trains the same
specification ``n_runs`` times from a fresh copy of the data and compares

* the data hash of each run, so a loader that is not deterministic is caught;
* the held-out predicted probabilities, by the maximum absolute difference
  ``max_i |p_i^{(r)} - p_i^{(1)}|`` over runs ``r``;
* the fitted coefficients, for models that have them;
* the accept or decline decisions at a fixed threshold.

A tolerance of zero is too strict across platforms because BLAS kernels may
sum in a different order, so the comparison uses an absolute tolerance. A
second fit with the next seed is reported alongside, on the test rows the two
splits share. It changes both the split and the estimator, so it measures
the variation that fixing the seed removes and gives the tolerance a scale.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.data.io import load_dataset
from credit_risk.features.engineering import build_xy
from credit_risk.models.registry import build_model
from credit_risk.monitoring.tracking import data_hash

DataSource: TypeAlias = pd.DataFrame | str | Path | Callable[[], pd.DataFrame]


@dataclass(frozen=True)
class RunOutput:
    """Outputs of one training run that the check compares."""

    data_hash: str
    probabilities: np.ndarray
    coefficients: np.ndarray | None


@dataclass(frozen=True)
class ReproducibilityResult:
    """Differences between repeated runs and against a changed seed."""

    model: str
    seed: int
    n_runs: int
    atol: float
    threshold: float
    data_hashes_identical: bool
    max_abs_prob_diff: float
    max_abs_coef_diff: float | None
    decisions_identical: bool
    seed_sensitivity: float | None

    @property
    def coefficients_ok(self) -> bool:
        diff = self.max_abs_coef_diff
        return diff is None or diff <= self.atol

    @property
    def passed(self) -> bool:
        return (
            self.data_hashes_identical
            and self.max_abs_prob_diff <= self.atol
            and self.coefficients_ok
            and self.decisions_identical
        )

    def to_markdown(self) -> str:
        def fmt(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.3g}"

        lines = [
            f"# Reproducibility check: {self.model}",
            "",
            f"Runs: {self.n_runs}, seed {self.seed}, absolute tolerance "
            f"{self.atol:g}, decision threshold {self.threshold:g}.",
            "",
            "| Check | Value | Result |",
            "|---|---|---|",
            f"| Data hash identical across runs | {self.data_hashes_identical} | "
            f"{_mark(self.data_hashes_identical)} |",
            f"| Max abs difference in PD | {fmt(self.max_abs_prob_diff)} | "
            f"{_mark(self.max_abs_prob_diff <= self.atol)} |",
            f"| Max abs difference in coefficients | "
            f"{fmt(self.max_abs_coef_diff)} | "
            f"{_mark(self.coefficients_ok)} |",
            f"| Decisions identical | {self.decisions_identical} | "
            f"{_mark(self.decisions_identical)} |",
            "",
            f"Max abs difference in PD with seed {self.seed + 1}: "
            f"{fmt(self.seed_sensitivity)}, on the test rows both splits "
            "share. The split changes with the seed, so this is the variation "
            "that fixing the seed removes, not a test.",
            "",
            f"Overall: {'pass' if self.passed else 'fail'}.",
        ]
        return "\n".join(lines) + "\n"


def _mark(ok: bool) -> str:
    return "pass" if ok else "fail"


def _load(source: DataSource) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    if callable(source):
        return source()
    return load_dataset(source)


def coefficient_vector(estimator) -> np.ndarray | None:
    """Coefficients of a fitted linear model, or None when there are none.

    Looks at the estimator, the last step of a pipeline and the ``model_``
    attribute used by the scorecard.
    """
    candidates = [estimator]
    if hasattr(estimator, "steps"):
        candidates.append(estimator.steps[-1][1])
    if hasattr(estimator, "model_"):
        candidates.append(estimator.model_)
    for candidate in candidates:
        coef = getattr(candidate, "coef_", None)
        if coef is not None:
            intercept = np.atleast_1d(getattr(candidate, "intercept_", []))
            return np.concatenate([np.ravel(coef), intercept]).astype(float)
    return None


def train_once(
    source: DataSource,
    model: str = "logistic",
    seed: int = 0,
    test_size: float = 0.3,
    **params,
) -> RunOutput:
    """Train one model from scratch and return what the check compares."""
    df = _load(source)
    X, y = build_xy(df)
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    if model == "logistic":
        params = {"random_state": seed, **params}
    estimator = build_model(model, **params)
    estimator.fit(X_train, y_train)
    return RunOutput(
        data_hash=data_hash(df),
        probabilities=np.asarray(estimator.predict_proba(X_test)[:, 1], float),
        coefficients=coefficient_vector(estimator),
    )


def check_reproducibility(
    source: DataSource,
    model: str = "logistic",
    seed: int = 0,
    n_runs: int = 2,
    atol: float = 1e-8,
    threshold: float = 0.5,
    test_size: float = 0.3,
    compare_seed: bool = True,
    **params,
) -> ReproducibilityResult:
    """Retrain ``n_runs`` times and compare predictions and coefficients.

    Parameters
    ----------
    source
        A data frame, a path for :func:`credit_risk.data.io.load_dataset`, or
        a function returning a data frame. A path or function is read again
        for every run.
    model
        Registry name passed to :func:`credit_risk.models.registry.build_model`.
    seed
        Seed of the split and of the estimator where the registry exposes one.
    n_runs
        Number of repeated runs, at least two.
    atol
        Absolute tolerance for probabilities and coefficients.
    threshold
        PD cut-off at which decisions are compared.
    compare_seed
        Also fit with ``seed + 1`` and report the change in predictions.

    Returns
    -------
    ReproducibilityResult
    """
    if n_runs < 2:
        raise ValueError("n_runs must be at least 2")
    runs = [train_once(source, model, seed, test_size, **params) for _ in range(n_runs)]
    base = runs[0]
    prob_diff = max(
        float(np.max(np.abs(run.probabilities - base.probabilities)))
        for run in runs[1:]
    )
    coef_diff: float | None = None
    if base.coefficients is not None:
        coef_diff = max(
            float(np.max(np.abs(run.coefficients - base.coefficients)))
            for run in runs[1:]
            if run.coefficients is not None
        )
    decisions = [run.probabilities >= threshold for run in runs]
    sensitivity = None
    if compare_seed:
        # The split changes with the seed, so the shifted run is scored on
        # its own test rows; compare on the rows the two splits share.
        other = train_once(source, model, seed + 1, test_size, **params)
        sensitivity = _shared_row_difference(
            source, seed, seed + 1, test_size, base, other
        )
    return ReproducibilityResult(
        model=model,
        seed=seed,
        n_runs=n_runs,
        atol=atol,
        threshold=threshold,
        data_hashes_identical=len({run.data_hash for run in runs}) == 1,
        max_abs_prob_diff=prob_diff,
        max_abs_coef_diff=coef_diff,
        decisions_identical=all(np.array_equal(decisions[0], d) for d in decisions),
        seed_sensitivity=sensitivity,
    )


def _test_index(source: DataSource, seed: int, test_size: float) -> pd.Index:
    X, y = build_xy(_load(source))
    _, X_test, _, _ = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    return X_test.index


def _shared_row_difference(
    source: DataSource,
    seed_a: int,
    seed_b: int,
    test_size: float,
    run_a: RunOutput,
    run_b: RunOutput,
) -> float | None:
    index_a = _test_index(source, seed_a, test_size)
    index_b = _test_index(source, seed_b, test_size)
    a = pd.Series(run_a.probabilities, index=index_a)
    b = pd.Series(run_b.probabilities, index=index_b)
    shared = index_a.intersection(index_b)
    if len(shared) == 0:
        return None
    return float(np.max(np.abs(a.loc[shared] - b.loc[shared])))
