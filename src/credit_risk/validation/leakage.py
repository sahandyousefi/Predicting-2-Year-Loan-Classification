"""Leakage and sample integrity audit.

Three screens that are cheap enough to run before every fit:

* a single-feature AUC screen, since no single bureau attribute should
  separate two-year delinquency almost perfectly;
* a column-name screen for fields that are only known after the outcome;
* exact and near-duplicate rows shared by the training and test samples,
  which inflate holdout metrics, and identical inputs with conflicting labels.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

POST_OUTCOME_PATTERN = re.compile(
    r"charge.?off|default|recover|collection|write.?off|delinq|dlq|"
    r"settle|bankrupt|repossess|status|outcome|closed",
    re.IGNORECASE,
)


def feature_auc_screen(
    X: pd.DataFrame, y: pd.Series, threshold: float = 0.9
) -> pd.DataFrame:
    """Oriented ROC-AUC of each numeric column taken alone.

    Parameters
    ----------
    X : DataFrame
        Candidate inputs. Non-numeric columns are skipped.
    y : Series
        Binary target aligned with ``X``.
    threshold : float
        Columns with an oriented AUC at or above this value are flagged.

    Returns
    -------
    DataFrame
        One row per column with ``auc`` (``max(AUC, 1 - AUC)`` on the rows
        where the column is present), ``direction`` (+1 when larger values
        mean more risk), ``missing_rate`` and ``flagged``, sorted by AUC.
    """
    y = pd.Series(np.asarray(y), index=X.index)
    rows = []
    for column in X.select_dtypes("number").columns:
        values = X[column]
        present = values.notna()
        target = y[present]
        if target.nunique() < 2 or values[present].nunique() < 2:
            auc = 0.5
        else:
            auc = float(roc_auc_score(target, values[present]))
        rows.append(
            {
                "feature": column,
                "auc": max(auc, 1.0 - auc),
                "direction": 1 if auc >= 0.5 else -1,
                "missing_rate": float(1.0 - present.mean()),
            }
        )
    table = pd.DataFrame(rows, columns=["feature", "auc", "direction", "missing_rate"])
    table["flagged"] = table["auc"] >= threshold
    return table.sort_values("auc", ascending=False, ignore_index=True)


def post_outcome_columns(columns: list[str], target: str) -> list[str]:
    """Columns whose names suggest information recorded after the outcome."""
    return [c for c in columns if c != target and POST_OUTCOME_PATTERN.search(c)]


def _row_keys(frame: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(frame, index=False)


def _robust_scale(
    train: pd.DataFrame, other: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    median = train.median()
    spread = train.quantile(0.75) - train.quantile(0.25)
    spread = spread.where(spread > 0, train.std()).where(lambda s: s > 0, 1.0)

    def scale(frame: pd.DataFrame) -> np.ndarray:
        return ((frame.fillna(median) - median) / spread).to_numpy(float)

    return scale(train), scale(other)


def sample_overlap(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    tolerance: float = 0.05,
) -> dict[str, float | int]:
    """Exact and near-duplicate test rows relative to the training sample.

    Parameters
    ----------
    X_train, X_test : DataFrame
        Inputs with the same numeric columns.
    tolerance : float
        A test row that is not an exact copy is a near duplicate when its
        Euclidean distance to the closest training row, after centring on the
        training median and dividing by the training interquartile range, is
        at most this value.

    Returns
    -------
    dict
        Counts and shares of exact and near-duplicate test rows.
    """
    columns = list(X_train.select_dtypes("number").columns)
    train, test = X_train[columns], X_test[columns]
    exact = _row_keys(test).isin(set(_row_keys(train))).to_numpy()
    near = np.zeros(len(test), dtype=bool)
    if (~exact).any() and len(train):
        a, b = _robust_scale(train, test.loc[~exact])
        distance, _ = NearestNeighbors(n_neighbors=1).fit(a).kneighbors(b)
        near[~exact] = distance[:, 0] <= tolerance
    n = max(len(test), 1)
    return {
        "n_test": len(test),
        "exact_duplicates": int(exact.sum()),
        "exact_share": float(exact.sum() / n),
        "near_duplicates": int(near.sum()),
        "near_share": float(near.sum() / n),
    }


def label_conflicts(X: pd.DataFrame, y: pd.Series) -> int:
    """Rows whose exact input vector also appears with the other label."""
    keys = _row_keys(X.select_dtypes("number")).to_numpy()
    labels = pd.Series(np.asarray(y), index=keys)
    n_labels = labels.groupby(level=0).nunique()
    conflicting = n_labels.index[n_labels > 1]
    return int(np.isin(keys, conflicting).sum())


@dataclass
class LeakageAudit:
    """Results of :func:`audit_leakage`."""

    feature_auc: pd.DataFrame
    post_outcome: list[str]
    overlap: dict[str, float | int]
    label_conflicts: int
    findings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings

    def to_markdown(self) -> str:
        lines = ["# Leakage and integrity audit", ""]
        lines += [f"- {f}" for f in self.findings] or ["- No findings."]
        lines += ["", "| Feature | AUC | Direction | Missing | Flagged |"]
        lines += ["|---|---:|---:|---:|---|"]
        for row in self.feature_auc.itertuples(index=False):
            lines.append(
                f"| {row.feature} | {row.auc:.3f} | {row.direction:+d} "
                f"| {row.missing_rate:.1%} | {'yes' if row.flagged else 'no'} |"
            )
        o = self.overlap
        lines += [
            "",
            f"Test rows: {o['n_test']}; exact copies of a training row: "
            f"{o['exact_duplicates']} ({o['exact_share']:.2%}); near copies: "
            f"{o['near_duplicates']} ({o['near_share']:.2%}). Rows whose inputs "
            f"also appear with the other label: {self.label_conflicts}.",
        ]
        return "\n".join(lines) + "\n"


def audit_leakage(
    df: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    seed: int = 42,
    auc_threshold: float = 0.9,
    tolerance: float = 0.05,
    max_duplicate_share: float = 0.01,
) -> LeakageAudit:
    """Run all screens on the split used for model development.

    The split is stratified with the same ``test_size`` and ``seed`` as
    training, so the overlap figures describe the holdout actually reported.
    """
    X = df.drop(columns=[target])
    y = df[target].astype(int)
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    screen = feature_auc_screen(X_train, y_train, auc_threshold)
    names = post_outcome_columns(list(X.columns), target)
    overlap = sample_overlap(X_train, X_test, tolerance)
    conflicts = label_conflicts(X, y)

    findings = [
        f"{r.feature} alone reaches AUC {r.auc:.3f} on the training sample"
        for r in screen.itertuples(index=False)
        if r.flagged
    ]
    findings += [f"{c} looks like a post-outcome field" for c in names]
    for kind in ("exact", "near"):
        share = float(overlap[f"{kind}_share"])
        if share > max_duplicate_share:
            findings.append(
                f"{share:.2%} of test rows are {kind} copies of training rows"
            )
    return LeakageAudit(screen, names, overlap, conflicts, findings)
