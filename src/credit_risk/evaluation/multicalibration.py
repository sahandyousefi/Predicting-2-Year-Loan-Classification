"""Calibration of PDs within intersections of borrower segments.

A model can be calibrated overall and still overstate the risk of young
borrowers with low utilization while understating it for young borrowers with
high utilization. The errors cancel in a reliability curve and do not cancel in
the decisions of either segment. The audit compares the mean PD with the
default rate in every segment and every pair of segments of six inputs, and
judges the largest standardized gap against its distribution when the PDs are
true, which accounts for the number of segments and their overlap.

Multicalibration (Hébert-Johnson et al., 2018) corrects the PDs after
training: while some cell, a segment crossed with a band of the current PD,
has a significant gap, the log-odds of that cell are shifted to close it. The
corrections are learned on a calibration sample and applied in the same order
to new applicants. Corrections overlap, so the result is not a single monotone
map and the ranking of applicants can change.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.config import CostConfig
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.evaluation.calibration import expected_calibration_error
from credit_risk.evaluation.calibration_selection import PlattCalibrator
from credit_risk.evaluation.thresholds import breakeven_pd
from credit_risk.features.engineering import build_xy
from credit_risk.models.linear import make_logistic

_EPS = 1e-6
# Cut points between bands; None marks inputs cut at their sample terciles.
BANDS: dict[str, tuple[float, ...] | None] = {
    "age": (35, 55),
    "rev_util": (0.3, 0.7),
    "late_total": (1,),
    "monthly_inc": None,
    "debt_ratio": None,
    "dependents": (1,),
}
METHODS = ("logistic", "platt", "multicalibrated", "hist_gbm")


def _clip(p) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)


class SegmentGrid:
    """Membership of applicants in single segments and pairs of segments."""

    def __init__(self, depth: int = 2) -> None:
        if depth not in (1, 2):
            raise ValueError("depth must be 1 or 2")
        self.depth = depth

    @staticmethod
    def _inputs(df: pd.DataFrame) -> pd.DataFrame:
        late = df["late_30_59"] + df["late_60_89"] + df["late_90"]
        return df.assign(late_total=late)[list(BANDS)]

    def fit(self, df: pd.DataFrame) -> SegmentGrid:
        values = self._inputs(df)
        self.edges_ = {
            name: np.array(cuts)
            if cuts is not None
            else np.quantile(values[name], [1 / 3, 2 / 3])
            for name, cuts in BANDS.items()
        }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Boolean frame with one column per segment."""
        values = self._inputs(df)
        single: dict[str, dict[str, np.ndarray]] = {}
        for name, edges in self.edges_.items():
            band = np.searchsorted(edges, values[name].to_numpy(), side="right")
            labels = [f"{name} < {edges[0]:.4g}"]
            labels += [
                f"{name} {a:.4g} to {b:.4g}" for a, b in zip(edges[:-1], edges[1:])
            ]
            labels.append(f"{name} >= {edges[-1]:.4g}")
            single[name] = {label: band == i for i, label in enumerate(labels)}
        out = {k: v for bands in single.values() for k, v in bands.items()}
        if self.depth == 2:
            for a, b in combinations(single, 2):
                for (la, ma), (lb, mb) in (
                    (x, y) for x in single[a].items() for y in single[b].items()
                ):
                    out[f"{la} & {lb}"] = ma & mb
        return pd.DataFrame(out, index=df.index)


def _gap_statistics(
    member: csr_matrix, p: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Observed minus expected defaults and their z values per column.

    ``y`` may hold one outcome vector per column, in which case the results
    have one column per vector.
    """
    excess = member.T @ (y - (p if y.ndim == 1 else p[:, None]))
    sd = np.sqrt(np.maximum(member.T @ (p * (1 - p)), 1e-12))
    return excess, excess / (sd if y.ndim == 1 else sd[:, None])


def _column_sums(m: csr_matrix) -> np.ndarray:
    return np.asarray(m.sum(axis=0)).ravel()


def max_gap_limit(
    member: csr_matrix,
    p: np.ndarray,
    alpha: float = 0.05,
    n_sim: int = 500,
    seed: int = 0,
) -> float:
    """Upper ``alpha`` point of the largest absolute z when the PDs are true."""
    rng = np.random.default_rng(seed)
    largest = []
    for _ in range(max(n_sim // 100, 1)):
        y = (rng.uniform(size=(len(p), min(n_sim, 100))) < p[:, None]).astype(float)
        largest.append(np.abs(_gap_statistics(member, p, y)[1]).max(axis=0))
    return float(np.quantile(np.concatenate(largest), 1 - alpha))


@dataclass(frozen=True)
class SegmentAudit:
    """Calibration gap of every segment and the joint significance limit."""

    table: pd.DataFrame
    limit: float

    @property
    def n_flagged(self) -> int:
        return int(self.table["flagged"].sum())


def audit_segments(
    y_true,
    pd_hat,
    segments: pd.DataFrame,
    min_size: int = 100,
    alpha: float = 0.05,
    n_sim: int = 500,
    seed: int = 0,
) -> SegmentAudit:
    """Compare mean PD and default rate in each segment.

    A segment is flagged when its absolute z exceeds the limit that the
    largest of all segments exceeds with probability ``alpha`` under
    calibrated PDs. Segments with fewer than ``min_size`` applicants are left
    out.
    """
    y, p = np.asarray(y_true, dtype=float), _clip(pd_hat)
    size = segments.to_numpy().sum(axis=0)
    kept = segments.loc[:, size >= min_size]
    if kept.shape[1] == 0:
        raise ValueError("no segment reaches min_size")
    member = csr_matrix(kept.to_numpy(dtype=float))
    n = kept.to_numpy().sum(axis=0)
    excess, z = _gap_statistics(member, p, y)
    limit = max_gap_limit(member, p, alpha, n_sim, seed)
    table = pd.DataFrame(
        {
            "segment": kept.columns,
            "n": n.astype(int),
            "mean_pd": member.T @ p / n,
            "default_rate": member.T @ y / n,
            "gap": excess / n,
            "z": z,
            "flagged": np.abs(z) > limit,
        }
    )
    order = table["z"].abs().sort_values(ascending=False).index
    return SegmentAudit(table.loc[order].reset_index(drop=True), limit)


@dataclass(frozen=True)
class Correction:
    segment: str
    band: int
    shift: float


@dataclass
class Multicalibrator:
    """Post-processing that closes significant gaps cell by cell.

    Parameters
    ----------
    n_bands
        Bands of the PD, at quantiles of the calibration sample.
    min_size
        Fewest calibration applicants in a cell that may be corrected.
    alpha
        Probability of any correction when the PDs are already right.
    max_steps
        Largest number of corrections.
    """

    n_bands: int = 4
    min_size: int = 100
    alpha: float = 0.05
    max_steps: int = 100
    n_sim: int = 500
    seed: int = 0
    corrections_: list[Correction] = field(default_factory=list, init=False)

    def fit(self, pd_hat, y_true, segments: pd.DataFrame) -> Multicalibrator:
        p, y = _clip(pd_hat), np.asarray(y_true, dtype=float)
        self.edges_ = np.quantile(p, np.linspace(0, 1, self.n_bands + 1)[1:-1])
        self.corrections_ = []
        self.converged_ = False
        names = list(segments.columns)
        member = csr_matrix(segments.to_numpy(dtype=float))
        cells = self._cells(member, p)
        kept = _column_sums(cells) >= self.min_size
        self.limit_ = max_gap_limit(
            cells[:, kept], p, self.alpha, self.n_sim, self.seed
        )
        for _ in range(self.max_steps):
            cells = self._cells(member, p)
            size = _column_sums(cells)
            z = _gap_statistics(cells, p, y)[1]
            z[size < self.min_size] = 0
            j = int(np.abs(z).argmax())
            if abs(z[j]) <= self.limit_:
                self.converged_ = True
                break
            inside = cells[:, j].toarray().ravel() == 1
            # Half a default and half a good loan keep the rate off 0 and 1.
            rate = (y[inside].sum() + 0.5) / (size[j] + 1)
            shift = float(logit(rate) - logit(p[inside].mean()))
            column, band = divmod(j, self.n_bands)
            self.corrections_.append(Correction(names[column], band, shift))
            p[inside] = _clip(expit(logit(p[inside]) + shift))
        return self

    def _cells(self, member: csr_matrix, p: np.ndarray) -> csr_matrix:
        """Membership in every segment and PD band, bands varying fastest."""
        band = np.searchsorted(self.edges_, p, side="right")
        columns = member.indices * self.n_bands + np.repeat(
            band, np.diff(member.indptr)
        )
        shape = (member.shape[0], member.shape[1] * self.n_bands)
        return csr_matrix((member.data, columns, member.indptr), shape=shape)

    def predict(self, pd_hat, segments: pd.DataFrame) -> np.ndarray:
        p = _clip(pd_hat).copy()
        for c in self.corrections_:
            band = np.searchsorted(self.edges_, p, side="right")
            inside = segments[c.segment].to_numpy(dtype=bool) & (band == c.band)
            p[inside] = _clip(expit(logit(p[inside]) + c.shift))
        return p


@dataclass(frozen=True)
class MulticalibrationStudy:
    """Test sample means by method, and one draw by segment."""

    summary: pd.DataFrame
    segments: pd.DataFrame


def multicalibration_study(
    cost: CostConfig,
    interactions: Sequence[float] = (0.0, 2.0),
    n: int = 30_000,
    base_rate: float = 0.15,
    repeats: int = 10,
    seed: int = 0,
) -> MulticalibrationStudy:
    """Compare calibration maps with and without a missed interaction.

    Each draw is split into equal training, calibration and test samples. The
    base model is an additive logistic regression; ``interaction`` plants a
    utilization by age effect it cannot represent. Both maps are fitted on the
    calibration sample. Boosting fitted on the training and calibration
    samples together is the alternative of replacing the model. The summary
    holds means over ``repeats`` draws. The segment table describes the first
    draw at the last value of ``interactions``, largest gap of the base model
    first.
    """
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rows = []
    segments = pd.DataFrame()
    for strength in interactions:
        for r in range(repeats):
            frame = make_synthetic(
                SyntheticSpec(n, base_rate, seed + r, interaction=strength)
            )
            metrics, by_segment = _one_draw(frame, cost, strength, seed + r)
            rows += metrics
            if r == 0:
                segments = by_segment
    summary = pd.DataFrame(rows).groupby(["interaction", "method"], sort=False)
    return MulticalibrationStudy(summary.mean().reset_index(), segments)


def _one_draw(
    frame: pd.DataFrame, cost: CostConfig, strength: float, seed: int
) -> tuple[list[dict], pd.DataFrame]:
    X, target = build_xy(frame)
    y = target.to_numpy()
    third = len(frame) // 3
    tr, cal, te = np.split(np.arange(3 * third), 3)
    base = make_pipeline(StandardScaler(), make_logistic(C=1.0, class_weight=None)).fit(
        X.iloc[tr], y[tr]
    )
    p_cal = base.predict_proba(X.iloc[cal])[:, 1]
    p_te = base.predict_proba(X.iloc[te])[:, 1]
    grid = SegmentGrid().fit(frame.iloc[tr])
    s_cal, s_te = grid.transform(frame.iloc[cal]), grid.transform(frame.iloc[te])
    patched = Multicalibrator(seed=seed).fit(p_cal, y[cal], s_cal)
    both = np.concatenate([tr, cal])
    gbm = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, max_leaf_nodes=15, random_state=seed
    ).fit(X.iloc[both], y[both])
    scores = {
        "logistic": p_te,
        "platt": PlattCalibrator().fit(p_cal, y[cal]).predict(p_te),
        "multicalibrated": patched.predict(p_te, s_te),
        "hist_gbm": gbm.predict_proba(X.iloc[te])[:, 1],
    }
    cutoff = breakeven_pd(cost)
    gain = np.where(y[te] == 1, -cost.lgd, cost.margin) * cost.ead
    audits = {m: audit_segments(y[te], scores[m], s_te, seed=seed) for m in METHODS}
    out = []
    for method in METHODS:
        p, audit = scores[method], audits[method]
        approved = p < cutoff
        out.append(
            {
                "interaction": strength,
                "method": method,
                "ece": expected_calibration_error(y[te], p),
                "max_abs_z": audit.table["z"].abs().max(),
                "flagged": audit.n_flagged,
                "any_flagged": float(audit.n_flagged > 0),
                "corrections": len(patched.corrections_)
                if method == "multicalibrated"
                else 0,
                "auc": roc_auc_score(y[te], p),
                "brier": brier_score_loss(y[te], p),
                "approval_rate": approved.mean(),
                "changed": np.mean(approved != (p_te < cutoff)),
                "profit": gain[approved].sum() / third,
            }
        )
    columns = ["segment", "n", "default_rate"]
    by_segment = audits["logistic"].table[columns].copy()
    for method in ("logistic", "multicalibrated"):
        inside = [s_te[k].to_numpy() for k in by_segment["segment"]]
        p = scores[method]
        by_segment[f"pd_{method}"] = [p[m].mean() for m in inside]
        by_segment[f"approved_{method}"] = [(p[m] < cutoff).mean() for m in inside]
    return out, by_segment
