"""Counterfactual explanations with actionable recourse.

For a declined applicant a counterfactual is a nearby set of inputs that the
model would approve. It is only useful as advice if the applicant can act on
it, so the search is restricted (Ustun et al., 2019):

* immutable inputs (age, dependents, past delinquencies, real estate loans)
  never change; age is also a protected basis;
* actionable inputs move in one direction only, for example utilization and
  debt ratio may fall and income may rise, within stated bounds.

The model is treated as a black box over raw applicant attributes. The search
is greedy: each step takes the single move with the largest fall in PD per
unit of cost, where cost is the change scaled by a typical spread of the
input. A pruning pass then reverts any change that is not needed to stay
below the cut-off, so the result is minimal with respect to the moves taken.
Greedy search does not guarantee the cheapest counterfactual, and an empty
result means no recourse was found within the bounds, not that none exists.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from credit_risk.features.engineering import add_engineered_features

Predictor = Callable[[pd.DataFrame], np.ndarray]


@dataclass(frozen=True)
class Action:
    """How one input may change.

    ``direction`` is -1 (may only decrease), +1 (may only increase) or 0
    (immutable). ``step`` is the move per search step, relative to the current
    value when ``relative`` is true. ``limit`` bounds the total change, as a
    fraction of the original value when ``relative`` is true and in units of
    the input otherwise. ``scale`` converts a change into cost units.
    """

    name: str
    direction: int
    step: float = 0.0
    limit: float = 0.0
    scale: float = 1.0
    relative: bool = False
    integer: bool = False
    lower: float = 0.0

    def __post_init__(self) -> None:
        if self.direction not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0 or 1")
        if self.direction and (self.step <= 0 or self.limit <= 0 or self.scale <= 0):
            raise ValueError(f"{self.name}: step, limit and scale must be positive")

    def bounds(self, original: float) -> tuple[float, float]:
        span = self.limit * abs(original) if self.relative else self.limit
        if self.direction < 0:
            return max(original - span, self.lower), original
        if self.direction > 0:
            return original, original + span
        return original, original

    def move(self, value: float, original: float) -> float:
        size = self.step * max(abs(original), 1.0) if self.relative else self.step
        lo, hi = self.bounds(original)
        new = float(np.clip(value + self.direction * size, lo, hi))
        return float(np.round(new)) if self.integer else new


DEFAULT_ACTIONS: tuple[Action, ...] = (
    Action("rev_util", -1, step=0.05, limit=1.0, scale=0.3),
    Action("debt_ratio", -1, step=0.05, limit=1.0, scale=0.3),
    Action("monthly_inc", 1, step=0.05, limit=0.3, scale=2500.0, relative=True),
    Action("open_credit", -1, step=1, limit=4, scale=4.0, integer=True),
    Action("age", 0),
    Action("dependents", 0),
    Action("real_estate", 0),
    Action("late_30_59", 0),
    Action("late_60_89", 0),
    Action("late_90", 0),
)


@dataclass
class Counterfactual:
    pd_before: float
    pd_after: float
    threshold: float
    original: dict[str, float]
    proposal: dict[str, float]
    cost: float
    changes: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def found(self) -> bool:
        return self.pd_after < self.threshold


def bundle_predictor(model, features: Sequence[str]) -> Predictor:
    """PD from raw attributes for a fitted model on engineered features."""
    cols = list(features)

    def predict(raw: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(add_engineered_features(raw)[cols])[:, 1]

    return predict


def _cost(x: Mapping[str, float], x0: Mapping[str, float], actions) -> float:
    return float(sum(abs(x[a.name] - x0[a.name]) / a.scale for a in actions))


def find_counterfactual(
    predict: Predictor,
    applicant: Mapping[str, float],
    threshold: float,
    actions: Sequence[Action] = DEFAULT_ACTIONS,
    max_steps: int = 200,
) -> Counterfactual:
    """Greedy actionable counterfactual for one applicant.

    Parameters
    ----------
    predict : callable
        Maps a frame of raw attributes to PDs.
    applicant : mapping
        Raw attributes of the applicant.
    threshold : float
        Approval cut-off; the target is a PD strictly below it.
    actions : sequence of Action
        Allowed moves. Inputs without an action are held fixed.
    max_steps : int
        Upper bound on greedy steps.
    """
    x0 = {k: float(v) for k, v in applicant.items()}
    movable = [a for a in actions if a.direction and a.name in x0]
    x = dict(x0)
    p = p0 = float(predict(pd.DataFrame([x]))[0])

    for _ in range(max_steps):
        if p < threshold:
            break
        candidates = []
        for a in movable:
            new = a.move(x[a.name], x0[a.name])
            if new != x[a.name]:
                candidates.append({**x, a.name: new})
        if not candidates:
            break
        pds = predict(pd.DataFrame(candidates))
        cost_now = _cost(x, x0, movable)
        gains = [
            (p - q) / max(_cost(c, x0, movable) - cost_now, 1e-12)
            for c, q in zip(candidates, pds)
        ]
        best = int(np.argmax(gains))
        if pds[best] >= p:
            break
        x, p = candidates[best], float(pds[best])

    if p < threshold:
        x, p = _prune(predict, x, x0, threshold, movable, p)
    changes = {k: (x0[k], x[k]) for k in x0 if x[k] != x0[k]}
    return Counterfactual(
        pd_before=p0,
        pd_after=p,
        threshold=float(threshold),
        original=x0,
        proposal=x,
        cost=_cost(x, x0, movable),
        changes=changes,
    )


def _prune(predict, x, x0, threshold, movable, p):
    """Revert changes, most expensive first, while staying below threshold."""
    order = sorted(
        (a for a in movable if x[a.name] != x0[a.name]),
        key=lambda a: abs(x[a.name] - x0[a.name]) / a.scale,
        reverse=True,
    )
    for a in order:
        trial = {**x, a.name: x0[a.name]}
        q = float(predict(pd.DataFrame([trial]))[0])
        if q < threshold:
            x, p = trial, q
    return x, p


def recourse_summary(
    predict: Predictor,
    applicants: pd.DataFrame,
    threshold: float,
    actions: Sequence[Action] = DEFAULT_ACTIONS,
) -> pd.DataFrame:
    """Counterfactual for each declined applicant, one row per applicant.

    Columns give the PD before and after, whether recourse was found, its
    cost and the proposed value of every actionable input.
    """
    pds = predict(applicants)
    rows = []
    for (idx, row), p in zip(applicants.iterrows(), pds):
        if p < threshold:
            continue
        cf = find_counterfactual(predict, row.to_dict(), threshold, actions)
        out = {
            "index": idx,
            "pd_before": cf.pd_before,
            "pd_after": cf.pd_after,
            "found": cf.found,
            "cost": cf.cost if cf.found else np.nan,
            "n_changes": len(cf.changes) if cf.found else 0,
        }
        for a in actions:
            if a.direction and a.name in cf.proposal:
                out[f"new_{a.name}"] = cf.proposal[a.name]
        rows.append(out)
    return pd.DataFrame(rows)
