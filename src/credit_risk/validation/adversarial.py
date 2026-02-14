"""Adversarial validation between a development and a scoring sample.

A classifier is trained to tell the two samples apart. If it cannot do better
than chance, the scoring population looks like the development population in
every combination of inputs, not only in each marginal distribution that PSI
examines. If it can, its out-of-fold probabilities identify the inputs that
moved and give density-ratio weights that make the development sample
resemble the scoring sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from credit_risk.evaluation.delong import auc_confidence_interval


def _default_classifier(seed: int) -> ClassifierMixin:
    # Shallow, heavily regularized trees: the probabilities feed density-ratio
    # weights, and an overfitted domain classifier makes them extreme.
    return HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=200,
        random_state=seed,
    )


@dataclass
class AdversarialResult:
    """Results of :func:`adversarial_validation`.

    Attributes
    ----------
    auc, auc_low, auc_high : float
        Out-of-fold AUC of the domain classifier with a DeLong interval.
    shift : bool
        True when the interval excludes 0.5 and the AUC reaches ``min_auc``.
    drivers : DataFrame
        Per input: mean drop in fold AUC when the input is permuted, and the
        oriented AUC of the input alone.
    weights : ndarray
        Importance weight of each reference row, normalized to mean one.
    effective_sample_size : float
        Kish effective sample size of the weighted reference sample.
    """

    auc: float
    auc_low: float
    auc_high: float
    shift: bool
    drivers: pd.DataFrame
    weights: np.ndarray
    effective_sample_size: float

    def to_markdown(self, top: int = 10) -> str:
        verdict = "shift detected" if self.shift else "no material shift"
        lines = [
            "# Adversarial validation",
            "",
            f"Domain classifier AUC {self.auc:.3f} "
            f"(95% CI {self.auc_low:.3f} to {self.auc_high:.3f}): {verdict}. "
            f"Effective sample size of the reweighted reference sample: "
            f"{self.effective_sample_size:.0f} of {len(self.weights)}.",
            "",
            "| Feature | Permutation AUC drop | Univariate AUC |",
            "|---|---:|---:|",
        ]
        for row in self.drivers.head(top).itertuples(index=False):
            lines.append(
                f"| {row.feature} | {row.importance:.4f} | {row.univariate_auc:.3f} |"
            )
        return "\n".join(lines) + "\n"


def _oriented_auc(y: np.ndarray, x: pd.Series) -> float:
    present = x.notna().to_numpy()
    if x[present].nunique() < 2 or len(np.unique(y[present])) < 2:
        return 0.5
    auc = float(roc_auc_score(y[present], x[present]))
    return max(auc, 1.0 - auc)


def importance_weights(
    proba: np.ndarray, n_reference: int, n_current: int, clip: float = 0.95
) -> np.ndarray:
    r"""Density-ratio weights from domain probabilities.

    With :math:`p(x) = P(\text{current} \mid x)`, Bayes' rule gives
    :math:`q_{cur}(x) / q_{ref}(x) = \frac{p(x)}{1 - p(x)} \cdot
    \frac{n_{ref}}{n_{cur}}`. Probabilities are clipped to
    ``[1 - clip, clip]`` so a few confidently separated rows cannot dominate,
    and the weights are scaled to mean one.
    """
    p = np.clip(np.asarray(proba, float), 1.0 - clip, clip)
    w = p / (1.0 - p) * (n_reference / n_current)
    return w / w.mean()


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size, :math:`(\\sum w)^2 / \\sum w^2`."""
    w = np.asarray(weights, float)
    return float(w.sum() ** 2 / np.square(w).sum())


def adversarial_validation(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str] | None = None,
    classifier: ClassifierMixin | None = None,
    n_folds: int = 5,
    min_auc: float = 0.55,
    clip: float = 0.95,
    seed: int = 0,
) -> AdversarialResult:
    """Fit a domain classifier by cross-validation and summarize the shift.

    Parameters
    ----------
    reference, current : DataFrame
        Development and scoring samples. Only ``features`` are used; by default
        all numeric columns present in both.
    classifier : estimator, optional
        Any probabilistic classifier that accepts missing values. Defaults to
        histogram gradient boosting, which captures interactions that PSI on
        single inputs cannot see.
    n_folds : int
        Folds for the out-of-fold probabilities and permutation importance.
    min_auc : float
        Smallest AUC treated as material. Large samples make tiny, harmless
        differences statistically significant, so significance alone is not
        enough.
    clip : float
        Probability clipping used for the importance weights.
    seed : int
        Seed for folds, the classifier and the permutations.

    Notes
    -----
    The DeLong interval treats the out-of-fold scores as if they came from one
    model, which slightly understates their variance.
    """
    if features is None:
        common = reference.select_dtypes("number").columns
        features = [c for c in common if c in current.columns]
    X = pd.concat([reference[features], current[features]], ignore_index=True)
    y = np.r_[np.zeros(len(reference), int), np.ones(len(current), int)]
    base = classifier if classifier is not None else _default_classifier(seed)
    rng = np.random.default_rng(seed)

    proba = np.zeros(len(X))
    drops = np.zeros((n_folds, len(features)))
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (fit_idx, val_idx) in enumerate(folds.split(X, y)):
        model = clone(base).fit(X.iloc[fit_idx], y[fit_idx])
        X_val, y_val = X.iloc[val_idx], y[val_idx]
        proba[val_idx] = model.predict_proba(X_val)[:, 1]
        fold_auc = roc_auc_score(y_val, proba[val_idx])
        for j, column in enumerate(features):
            permuted = X_val.copy()
            permuted[column] = rng.permutation(permuted[column].to_numpy())
            drops[k, j] = fold_auc - roc_auc_score(
                y_val, model.predict_proba(permuted)[:, 1]
            )

    auc, low, high = auc_confidence_interval(y, proba)
    drivers = pd.DataFrame(
        {
            "feature": features,
            "importance": drops.mean(axis=0),
            "univariate_auc": [_oriented_auc(y, X[c]) for c in features],
        }
    ).sort_values("importance", ascending=False, ignore_index=True)
    weights = importance_weights(
        proba[: len(reference)], len(reference), len(current), clip
    )
    return AdversarialResult(
        auc=auc,
        auc_low=low,
        auc_high=high,
        shift=bool(low > 0.5 and auc >= min_auc),
        drivers=drivers,
        weights=weights,
        effective_sample_size=effective_sample_size(weights),
    )
