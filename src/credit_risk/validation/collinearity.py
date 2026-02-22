"""Multicollinearity diagnostics for the model inputs.

Engineered features are often close transforms of the base attributes
(``log_debt_ratio`` and ``debt_ratio`` carry the same ranking), which leaves
discrimination unchanged but makes individual coefficients unstable and can
flip their signs. A validator reads three things here:

* variance inflation factors, ``VIF_j = 1 / (1 - R_j^2)``, where ``R_j^2`` is
  from the regression of input ``j`` on all other inputs;
* clusters of inputs whose absolute Spearman correlation exceeds a threshold,
  from average-linkage clustering on the distance ``1 - |rho|``;
* the sign of each standardized logistic coefficient against the expected
  direction of risk, alongside the univariate sign, since a sign that differs
  between the two fits is the usual symptom of collinearity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import roc_auc_score

from credit_risk.models.linear import logistic_regression
from credit_risk.models.monotonic import EXPECTED_DIRECTION


def _prepare(X: pd.DataFrame) -> pd.DataFrame:
    numeric = X.select_dtypes("number")
    numeric = numeric.fillna(numeric.median())
    varying = numeric.columns[numeric.std() > 0]
    return numeric[varying]


def variance_inflation(X: pd.DataFrame) -> pd.DataFrame:
    """Variance inflation factor and auxiliary R-squared of each input.

    Parameters
    ----------
    X : DataFrame
        Numeric inputs. Missing values are filled with the column median and
        constant columns are dropped.

    Returns
    -------
    DataFrame
        ``feature``, ``r_squared`` and ``vif``, sorted by VIF. An input that
        is an exact linear combination of the others has an infinite VIF.
    """
    data = _prepare(X)
    z = ((data - data.mean()) / data.std()).to_numpy(float)
    rows = []
    for j, column in enumerate(data.columns):
        others = np.delete(z, j, axis=1)
        if others.shape[1] == 0:
            r2 = 0.0
        else:
            beta, *_ = np.linalg.lstsq(others, z[:, j], rcond=None)
            resid = z[:, j] - others @ beta
            r2 = float(1.0 - resid @ resid / (z[:, j] @ z[:, j]))
        r2 = min(max(r2, 0.0), 1.0)
        vif = np.inf if 1.0 - r2 < 1e-10 else 1.0 / (1.0 - r2)
        rows.append({"feature": column, "r_squared": r2, "vif": vif})
    table = pd.DataFrame(rows, columns=["feature", "r_squared", "vif"])
    return table.sort_values("vif", ascending=False, ignore_index=True)


def correlation_clusters(X: pd.DataFrame, threshold: float = 0.8) -> list[list[str]]:
    """Groups of inputs linked by absolute Spearman correlation.

    Average-linkage clustering on ``1 - |rho|`` cut at ``1 - threshold``.
    Only clusters with two or more members are returned, largest first.
    """
    data = _prepare(X)
    if data.shape[1] < 2:
        return []
    rho = data.corr(method="spearman").abs().to_numpy()
    distance = np.clip(1.0 - rho, 0.0, None)
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=False), method="average")
    labels = fcluster(tree, t=1.0 - threshold, criterion="distance")
    groups: dict[int, list[str]] = {}
    for column, label in zip(data.columns, labels):
        groups.setdefault(int(label), []).append(column)
    clusters = [sorted(g) for g in groups.values() if len(g) > 1]
    return sorted(clusters, key=lambda g: (-len(g), g))


def coefficient_signs(
    X: pd.DataFrame,
    y: pd.Series,
    expected: dict[str, int] | None = None,
    C: float = 1e4,
) -> pd.DataFrame:
    """Standardized multivariate and univariate signs against expectations.

    Parameters
    ----------
    X : DataFrame
        Numeric inputs.
    y : Series
        Binary target.
    expected : dict, optional
        +1 when the PD should rise with the input, -1 when it should fall and
        0 when no direction is assumed. Defaults to
        :data:`credit_risk.models.monotonic.EXPECTED_DIRECTION`.
    C : float
        Inverse L2 strength; the default is close to an unpenalized fit, so
        the coefficients show what the data alone support.

    Returns
    -------
    DataFrame
        ``feature``, ``coefficient`` (per standard deviation), ``expected``,
        ``univariate`` (sign of the single-feature AUC), ``sign_ok`` and
        ``flipped`` (multivariate and univariate signs differ).
    """
    expected = EXPECTED_DIRECTION if expected is None else expected
    data = _prepare(X)
    z = (data - data.mean()) / data.std()
    target = np.asarray(y).astype(int)
    model = logistic_regression(C=C, max_iter=5000).fit(z, target)
    rows = []
    for column, coef in zip(data.columns, model.coef_[0]):
        auc = roc_auc_score(target, z[column])
        univariate = int(np.sign(auc - 0.5))
        direction = int(expected.get(column, 0))
        sign = int(np.sign(coef))
        rows.append(
            {
                "feature": column,
                "coefficient": float(coef),
                "expected": direction,
                "univariate": univariate,
                "sign_ok": direction == 0 or sign == direction,
                "flipped": univariate != 0 and sign != univariate,
            }
        )
    return pd.DataFrame(rows)


@dataclass
class CollinearityAudit:
    """Results of :func:`audit_collinearity`."""

    vif: pd.DataFrame
    clusters: list[list[str]]
    signs: pd.DataFrame
    findings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings

    def to_markdown(self) -> str:
        lines = ["# Multicollinearity diagnostics", ""]
        lines += [f"- {f}" for f in self.findings] or ["- No findings."]
        signs = self.signs.set_index("feature")
        lines += [
            "",
            "| Feature | VIF | Coefficient | Expected | Univariate | Sign |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for row in self.vif.itertuples(index=False):
            s = signs.loc[row.feature]
            verdict = "ok" if s["sign_ok"] else "wrong"
            if s["flipped"]:
                verdict += ", flipped"
            lines.append(
                f"| {row.feature} | {row.vif:.1f} | {s['coefficient']:+.3f} "
                f"| {int(s['expected']):+d} | {int(s['univariate']):+d} "
                f"| {verdict} |"
            )
        if self.clusters:
            lines += ["", "Correlation clusters:", ""]
            lines += [f"- {', '.join(c)}" for c in self.clusters]
        return "\n".join(lines) + "\n"


def audit_collinearity(
    X: pd.DataFrame,
    y: pd.Series,
    vif_threshold: float = 10.0,
    corr_threshold: float = 0.8,
    expected: dict[str, int] | None = None,
) -> CollinearityAudit:
    """Run the three diagnostics and list the findings for a reviewer.

    A VIF of 10 corresponds to an auxiliary R-squared of 0.9, the usual rule
    of thumb (Kutner et al., 2005). Findings are reported, not acted on: a
    high VIF matters for coefficient interpretation and reason codes, not for
    the ranking performance of the model.
    """
    vif = variance_inflation(X)
    clusters = correlation_clusters(X, corr_threshold)
    signs = coefficient_signs(X, y, expected)
    findings = [
        f"{r.feature} has VIF {r.vif:.1f}"
        for r in vif.itertuples(index=False)
        if r.vif >= vif_threshold
    ]
    findings += [
        f"{c} are correlated above |rho| = {corr_threshold:g}"
        for c in (", ".join(group) for group in clusters)
    ]
    findings += [
        f"{r.feature} coefficient {r.coefficient:+.3f} contradicts the "
        f"expected direction {r.expected:+d}"
        for r in signs.itertuples(index=False)
        if not r.sign_ok
    ]
    return CollinearityAudit(vif, clusters, signs, findings)
