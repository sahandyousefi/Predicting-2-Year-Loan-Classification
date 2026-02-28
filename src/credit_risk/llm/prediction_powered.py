"""Quality estimates that combine an LLM judge with a small reviewed sample.

Reviewers can read a few hundred notices or answers; a judge model can score
all of them, with errors. The judge's pass rate is precise and biased, the
reviewers' pass rate is unbiased and imprecise. Prediction-powered inference
(Angelopoulos et al., 2023a) uses the judge on every output and the reviewed
sample to measure and remove the judge's average error:

    estimate = mean(reviewer) + lam * (mean(judge, all others)
                                       - mean(judge, reviewed))

The interval is valid whatever the quality of the judge, provided that the
reviewed outputs are a random sample. ``lam = 1`` trusts the judge fully and
can be worse than ignoring it; the power-tuned value (Angelopoulos et al.,
2023b) goes to zero for a judge without information, so that little is lost.

The normal interval also needs some disagreements in the reviewed sample. When
outputs rarely fail and the judge is good there may be one or none, and the
interval is then far too narrow. For pass or fail scores the functions can add
half an observation to each cell of the two-by-two table of reviewer against
judge, as Agresti and Min (2005) do for matched proportions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

METHODS = (
    "reviewed only",
    "judge only",
    "ppi",
    "ppi tuned",
    "ppi tuned, adjusted",
)


@dataclass(frozen=True)
class MeanEstimate:
    """Estimated mean score with a normal interval."""

    estimate: float
    std_error: float
    lower: float
    upper: float
    weight: float


def _interval(
    estimate: float, variance: float, weight: float, confidence: float
) -> MeanEstimate:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    se = float(np.sqrt(variance))
    half = float(norm.ppf(0.5 + confidence / 2)) * se
    return MeanEstimate(estimate, se, estimate - half, estimate + half, weight)


def sample_mean(values, confidence: float = 0.95) -> MeanEstimate:
    """Mean of the scores of one sample, used for either rater alone."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        raise ValueError("at least two scores are required")
    return _interval(float(v.mean()), v.var(ddof=1) / len(v), 0.0, confidence)


def tuned_weight(reviewer, judge_reviewed, judge_rest, w=None) -> float:
    """Weight on the judge that minimizes the estimated variance.

    ``cov(reviewer, judge) / ((1 + n / N) var(judge))``, limited to [0, 1],
    where ``w`` optionally weights the reviewed outputs.
    """
    y, f = np.asarray(reviewer, dtype=float), np.asarray(judge_reviewed, dtype=float)
    rest = np.asarray(judge_rest, dtype=float)
    spread = rest.var(ddof=1)
    if spread == 0:
        return 0.0
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    n = w.sum()
    covariance = w @ ((y - w @ y / n) * (f - w @ f / n)) / (n - 1)
    return float(np.clip(covariance / ((1 + n / len(rest)) * spread), 0, 1))


def prediction_powered_mean(
    reviewer,
    judge_reviewed,
    judge_rest,
    weight: float | None = None,
    confidence: float = 0.95,
    adjust: bool = False,
) -> MeanEstimate:
    """Mean reviewer score of all outputs, with the judge as a control.

    Parameters
    ----------
    reviewer, judge_reviewed
        Scores of both raters on the randomly chosen reviewed outputs.
    judge_rest
        Judge scores of the outputs that were not reviewed.
    weight
        Weight on the judge; the power-tuned value if ``None``.
    confidence
        Two-sided level of the normal interval.
    adjust
        Add half an observation to each combination of reviewer and judge
        verdict. Requires scores of 0 and 1.
    """
    y, f = np.asarray(reviewer, dtype=float), np.asarray(judge_reviewed, dtype=float)
    rest = np.asarray(judge_rest, dtype=float)
    if y.shape != f.shape:
        raise ValueError("reviewer and judge scores must be paired")
    if len(y) < 2 or len(rest) < 2:
        raise ValueError("both samples need at least two scores")
    w = np.ones(len(y))
    if adjust:
        if not np.isin(np.concatenate([y, f, rest]), (0, 1)).all():
            raise ValueError("the adjustment requires scores of 0 and 1")
        y, f = np.append(y, [0, 0, 1, 1]), np.append(f, [0, 1, 0, 1])
        w = np.append(w, np.full(4, 0.5))
    lam = tuned_weight(y, f, rest, w) if weight is None else float(weight)
    n, corrected = w.sum(), y - lam * f
    mean = float(w @ corrected / n)
    variance = float(w @ (corrected - mean) ** 2 / (n - 1) / n)
    variance += lam**2 * float(rest.var(ddof=1)) / len(rest)
    return _interval(mean + lam * float(rest.mean()), variance, lam, confidence)


@dataclass(frozen=True)
class JudgeProfile:
    """Error rates of a pass or fail judge against reviewers.

    ``recall`` is the share of unacceptable outputs the judge fails and
    ``false_alarm`` the share of acceptable outputs it fails.
    """

    name: str
    recall: float
    false_alarm: float

    def __post_init__(self) -> None:
        if not (0 <= self.recall <= 1 and 0 <= self.false_alarm <= 1):
            raise ValueError("error rates must be in [0, 1]")

    def score(self, acceptable: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Judge scores, 1 for pass, given the reviewer verdicts."""
        fail = np.where(acceptable == 1, self.false_alarm, self.recall)
        return (rng.uniform(size=acceptable.shape) >= fail).astype(float)


def reviews_needed(
    pass_rate: float,
    judge: JudgeProfile,
    half_width: float,
    n_rest: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Reviews for a given half-width, without and with the tuned judge.

    Uses the population variances of pass or fail scores and treats the number
    of other outputs as fixed. The normal approximation is optimistic when the
    result implies only a few failures among the reviewed outputs.
    """
    if not 0 < pass_rate < 1 or half_width <= 0:
        raise ValueError("require 0 < pass_rate < 1 and half_width > 0")
    z = float(norm.ppf(0.5 + confidence / 2))
    target = (half_width / z) ** 2
    var_y = pass_rate * (1 - pass_rate)
    judge_pass = pass_rate * (1 - judge.false_alarm) + (1 - pass_rate) * (
        1 - judge.recall
    )
    var_f = judge_pass * (1 - judge_pass)
    cov = pass_rate * (1 - judge.false_alarm) - pass_rate * judge_pass
    alone = var_y / target
    r2 = cov**2 / (var_y * var_f) if var_f > 0 else 0.0

    # At the optimal weight the variance is var_y / n * (1 - r2 * N / (N + n)).
    def variance(n: float) -> float:
        return var_y / n * (1 - r2 * n_rest / (n_rest + n))

    low, high = 1e-9, alone
    for _ in range(200):
        mid = (low + high) / 2
        low, high = (mid, high) if variance(mid) > target else (low, mid)
    return alone, high


def coverage_study(
    judges: Sequence[JudgeProfile],
    pass_rate: float = 0.9,
    n_reviewed: int = 200,
    n_total: int = 5000,
    repeats: int = 4000,
    confidence: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Bias, coverage and width of each estimate for simulated outputs.

    Every repetition draws ``n_total`` outputs with the given reviewer pass
    rate and scores them with the judge. The reviewed outputs are a random
    sample of them.

    ``reviews_equivalent`` is the number of reviews that would give the
    reviewed-only interval the same width.
    """
    if not 1 < n_reviewed < n_total - 1:
        raise ValueError("n_reviewed must leave outputs on both sides")
    rng = np.random.default_rng(seed)
    rows = []
    for judge in judges:
        results: dict[str, list[MeanEstimate]] = {m: [] for m in METHODS}
        for _ in range(repeats):
            y = (rng.uniform(size=n_total) < pass_rate).astype(float)
            f = judge.score(y, rng)
            a, b = slice(None, n_reviewed), slice(n_reviewed, None)
            results["reviewed only"].append(sample_mean(y[a], confidence))
            results["judge only"].append(sample_mean(f, confidence))
            results["ppi"].append(
                prediction_powered_mean(y[a], f[a], f[b], 1.0, confidence)
            )
            results["ppi tuned"].append(
                prediction_powered_mean(y[a], f[a], f[b], None, confidence)
            )
            results["ppi tuned, adjusted"].append(
                prediction_powered_mean(y[a], f[a], f[b], None, confidence, True)
            )
        widths = {
            m: float(np.mean([e.upper - e.lower for e in r]))
            for m, r in results.items()
        }
        for method, estimates in results.items():
            low = np.array([e.lower for e in estimates])
            high = np.array([e.upper for e in estimates])
            ratio = widths["reviewed only"] / widths[method]
            rows.append(
                {
                    "judge": judge.name,
                    "method": method,
                    "bias": np.mean([e.estimate for e in estimates]) - pass_rate,
                    "coverage": np.mean((low <= pass_rate) & (pass_rate <= high)),
                    "width": widths[method],
                    "weight": np.mean([e.weight for e in estimates]),
                    "reviews_equivalent": n_reviewed * ratio**2
                    if method.startswith("ppi")
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def offline_judge_profile() -> JudgeProfile:
    """Error rates of the offline notice judge on the labeled drafts."""
    from credit_risk.llm.client import MockLLM
    from credit_risk.llm.judge import evaluate_agreement, rule_judge_responder

    summary, _ = evaluate_agreement(MockLLM(rule_judge_responder()))
    return JudgeProfile(
        "offline judge", summary["recall_unacceptable"], summary["false_alarm_rate"]
    )


def estimate_from_reviews(
    reviews: pd.DataFrame, confidence: float = 0.95
) -> pd.DataFrame:
    """Estimates for a table with ``judge`` and partly filled ``reviewer``.

    Both columns hold scores on the same scale, for example 1 for pass and 0
    for fail. Rows without a reviewer score are the outputs only the judge
    has seen.
    """
    missing = {"judge", "reviewer"} - set(reviews.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if reviews["judge"].isna().any():
        raise ValueError("every output needs a judge score")
    done = reviews["reviewer"].notna()
    y = reviews.loc[done, "reviewer"].to_numpy(dtype=float)
    f, rest = (reviews.loc[m, "judge"].to_numpy(dtype=float) for m in (done, ~done))
    estimates = {
        "reviewed only": sample_mean(y, confidence),
        "judge only": sample_mean(np.concatenate([f, rest]), confidence),
        "ppi tuned": prediction_powered_mean(y, f, rest, None, confidence),
    }
    if reviews[["judge", "reviewer"]].stack().dropna().isin((0, 1)).all():
        estimates["ppi tuned, adjusted"] = prediction_powered_mean(
            y, f, rest, None, confidence, adjust=True
        )
    return pd.DataFrame(
        [
            {"method": m, "estimate": e.estimate, "lower": e.lower, "upper": e.upper}
            for m, e in estimates.items()
        ]
    )
