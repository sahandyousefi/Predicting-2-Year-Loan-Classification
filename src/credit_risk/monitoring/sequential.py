"""Sequential monitoring of the score and the default rate.

The monitoring job compares one current sample with a reference sample. A
portfolio is scored continuously, though, and a small persistent shift is
seen earlier by accumulating evidence across batches than by testing each
batch alone. Two control charts are used on a standardized batch statistic
``z_t``, which is approximately standard normal while the process is in
control:

* two-sided CUSUM (Page, 1954): ``S_t^+ = max(0, S_{t-1}^+ + z_t - k)`` and
  ``S_t^- = max(0, S_{t-1}^- - z_t - k)``, with an alarm when either exceeds
  ``h``;
* EWMA (Roberts, 1959): ``E_t = lambda z_t + (1 - lambda) E_{t-1}``, with an
  alarm when ``|E_t|`` exceeds ``L sigma_t`` and
  ``sigma_t^2 = lambda / (2 - lambda) * (1 - (1 - lambda)^{2t})``.

Two batch statistics are standardized:

* the mean log-odds of the PD in a batch against its reference mean, scaled
  by the reference standard deviation over ``sqrt(n_t)``, which reacts to a
  change in the applicant population;
* the difference between observed and expected defaults,
  ``(sum y - sum p) / sqrt(sum p (1 - p))``, which reacts to a change in
  calibration once outcomes are known.

The run length of a chart is the number of batches until its first alarm.
Its mean while in control, ARL0, sets the false alarm rate, and its mean
after a shift sets the detection delay. Both are estimated by simulation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

_EPS = 1e-6


def logit(p: ArrayLike) -> np.ndarray:
    q = np.clip(np.asarray(p, float), _EPS, 1 - _EPS)
    return np.log(q / (1 - q))


@dataclass(frozen=True)
class ChartResult:
    """Path of a control chart over a sequence of batches.

    ``upper`` and ``lower`` are the CUSUM sums or the EWMA value and its
    negative, compared with ``limit``; ``alarm_at`` is the 1-based index of
    the first batch that breached the limit, or None.
    """

    name: str
    z: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    limit: np.ndarray
    alarm_at: int | None

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "batch": np.arange(1, len(self.z) + 1),
                "z": self.z,
                f"{self.name}_upper": self.upper,
                f"{self.name}_lower": self.lower,
                f"{self.name}_limit": self.limit,
                f"{self.name}_alarm": np.maximum(self.upper, self.lower) > self.limit,
            }
        )


def _first_alarm(upper: np.ndarray, lower: np.ndarray, limit: np.ndarray) -> int | None:
    breach = np.flatnonzero(np.maximum(upper, lower) > limit)
    return int(breach[0]) + 1 if breach.size else None


def cusum(z: ArrayLike, k: float = 0.5, h: float = 4.0) -> ChartResult:
    """Two-sided tabular CUSUM on a standardized statistic.

    Parameters
    ----------
    z
        Standardized batch statistics.
    k
        Reference value, usually half the shift to detect in standard
        deviations.
    h
        Decision interval.
    """
    values = np.asarray(z, float)
    upper = np.empty_like(values)
    lower = np.empty_like(values)
    s_up = s_low = 0.0
    for t, value in enumerate(values):
        s_up = max(0.0, s_up + value - k)
        s_low = max(0.0, s_low - value - k)
        upper[t], lower[t] = s_up, s_low
    limit = np.full_like(values, h)
    return ChartResult(
        "cusum", values, upper, lower, limit, _first_alarm(upper, lower, limit)
    )


def ewma(z: ArrayLike, lam: float = 0.2, L: float = 3.0) -> ChartResult:
    """EWMA chart with time-varying limits on a standardized statistic."""
    if not 0 < lam <= 1:
        raise ValueError("lam must be in (0, 1]")
    values = np.asarray(z, float)
    smoothed = np.empty_like(values)
    level = 0.0
    for t, value in enumerate(values):
        level = lam * value + (1 - lam) * level
        smoothed[t] = level
    steps = np.arange(1, len(values) + 1)
    limit = L * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * steps)))
    return ChartResult(
        "ewma",
        values,
        smoothed,
        -smoothed,
        limit,
        _first_alarm(smoothed, -smoothed, limit),
    )


def score_shift_z(reference_pd: ArrayLike, batches: Sequence[ArrayLike]) -> np.ndarray:
    """Standardized mean log-odds of each batch against the reference."""
    ref = logit(reference_pd)
    mu, sd = float(ref.mean()), float(ref.std(ddof=1))
    arrays = [np.asarray(b, float) for b in batches]
    return np.array([(logit(b).mean() - mu) / (sd / np.sqrt(b.size)) for b in arrays])


def calibration_z(
    batches_pd: Sequence[ArrayLike], batches_y: Sequence[ArrayLike]
) -> np.ndarray:
    """Standardized excess of observed over expected defaults per batch."""
    out = []
    for batch_pd, batch_y in zip(batches_pd, batches_y, strict=True):
        p = np.asarray(batch_pd, float)
        y = np.asarray(batch_y, float)
        var = float(np.sum(p * (1 - p)))
        out.append((float(y.sum()) - float(p.sum())) / np.sqrt(max(var, _EPS)))
    return np.array(out)


def monitor_batches(
    reference_pd: ArrayLike,
    batches_pd: Sequence[ArrayLike],
    batches_y: Sequence[ArrayLike] | None = None,
    k: float = 0.5,
    h: float = 4.0,
    lam: float = 0.2,
    L: float = 3.0,
) -> pd.DataFrame:
    """Score and calibration charts for a sequence of scored batches.

    Returns
    -------
    DataFrame
        One row per batch with the batch size, mean PD, each standardized
        statistic and the CUSUM and EWMA values, limits and alarm flags.
        Calibration columns are present only when outcomes are given.
    """
    arrays = [np.asarray(b, float) for b in batches_pd]
    table = pd.DataFrame(
        {
            "batch": np.arange(1, len(arrays) + 1),
            "n": [b.size for b in arrays],
            "mean_pd": [float(b.mean()) for b in arrays],
        }
    )
    statistics = {"score": score_shift_z(reference_pd, arrays)}
    if batches_y is not None:
        outcomes = [np.asarray(y, float) for y in batches_y]
        table["default_rate"] = [float(y.mean()) for y in outcomes]
        statistics["calibration"] = calibration_z(arrays, outcomes)
    for name, z in statistics.items():
        table[f"{name}_z"] = z
        for chart in (cusum(z, k, h), ewma(z, lam, L)):
            frame = chart.to_frame().drop(columns=["batch", "z"])
            table = pd.concat([table, frame.add_prefix(f"{name}_")], axis=1)
    return table


@dataclass(frozen=True)
class RunLength:
    """Summary of simulated run lengths of one chart in one scenario.

    ``mean`` is taken over runs that alarmed within the horizon, so it is a
    lower bound when ``alarmed_share`` is below one; ``median`` counts runs
    without an alarm as infinite.
    """

    chart: str
    scenario: str
    mean: float
    median: float
    alarmed_share: float
    n_sim: int


Chart = Callable[[np.ndarray], ChartResult]
Stream = Callable[[np.random.Generator], np.ndarray]


def simulate_run_lengths(
    charts: dict[str, Chart],
    simulate: Stream,
    n_sim: int = 500,
    seed: int = 0,
    scenario: str = "",
) -> list[RunLength]:
    """Run length of each chart over the same simulated streams."""
    rng = np.random.default_rng(seed)
    lengths = {name: np.full(n_sim, np.inf) for name in charts}
    for i in range(n_sim):
        z = simulate(rng)
        for name, chart in charts.items():
            alarm = chart(z).alarm_at
            if alarm is not None:
                lengths[name][i] = alarm
    out = []
    for name, values in lengths.items():
        finite = values[np.isfinite(values)]
        out.append(
            RunLength(
                chart=name,
                scenario=scenario,
                mean=float(finite.mean()) if finite.size else float("nan"),
                median=float(np.median(values)),
                alarmed_share=float(finite.size / n_sim),
                n_sim=n_sim,
            )
        )
    return out


def normal_stream(horizon: int, shift: float = 0.0, change_at: int = 0) -> Stream:
    """Standard normal statistics with a mean shift from batch ``change_at``."""

    def simulate(rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal(horizon)
        z[change_at:] += shift
        return z

    return simulate


def portfolio_stream(
    reference_pd: np.ndarray,
    pool_pd: np.ndarray,
    horizon: int,
    batch_size: int,
    tilt: float = 0.0,
    odds_ratio: float = 1.0,
    change_at: int = 0,
    statistic: str = "score",
) -> Stream:
    """Batches drawn from a scored pool, with a shift from ``change_at``.

    Before the change, applicants are drawn uniformly from ``pool_pd`` and
    outcomes are Bernoulli draws from their PD, so the model is calibrated
    by construction. After the change, applicants are drawn with weights
    proportional to ``exp(tilt * logit(pd))``, which moves the population
    toward higher risk for ``tilt > 0``, and the true default odds are the
    model odds times ``odds_ratio``, which makes the model optimistic for
    ``odds_ratio > 1``.
    """
    if statistic not in {"score", "calibration"}:
        raise ValueError("statistic must be 'score' or 'calibration'")
    pool = np.asarray(pool_pd, float)
    pool_logit = logit(pool)
    weights = np.exp(tilt * (pool_logit - pool_logit.mean()))
    weights /= weights.sum()
    ref_logit = logit(np.asarray(reference_pd, float))
    mu, sd = float(ref_logit.mean()), float(ref_logit.std(ddof=1))
    n_before = min(max(change_at, 0), horizon)

    def simulate(rng: np.random.Generator) -> np.ndarray:
        before = rng.choice(len(pool), size=(n_before, batch_size))
        after = rng.choice(len(pool), size=(horizon - n_before, batch_size), p=weights)
        idx = np.vstack([before, after])
        if statistic == "score":
            return (pool_logit[idx].mean(axis=1) - mu) / (sd / np.sqrt(batch_size))
        p = pool[idx]
        ratio = np.where(np.arange(horizon) >= n_before, odds_ratio, 1.0)[:, None]
        odds = p / (1 - p) * ratio
        y = rng.random(p.shape) < odds / (1 + odds)
        return (y.sum(axis=1) - p.sum(axis=1)) / np.sqrt(np.sum(p * (1 - p), axis=1))

    return simulate


def run_length_table(
    reference_pd: np.ndarray,
    pool_pd: np.ndarray,
    batch_size: int = 200,
    horizon: int = 300,
    tilts: Sequence[float] = (0.0, 0.05, 0.1),
    odds_ratios: Sequence[float] = (1.0, 1.1, 1.25),
    k: float = 0.5,
    h: float = 4.0,
    lam: float = 0.2,
    L: float = 3.0,
    n_sim: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Run lengths of both charts for population and calibration shifts.

    Every scenario shifts from the first batch, so the run length under no
    shift estimates ARL0 and under a shift the detection delay.
    ``default_rate_after`` is the expected default rate of a batch after the
    shift, to be read against the pool mean PD.
    """
    charts: dict[str, Chart] = {
        "cusum": lambda z: cusum(z, k, h),
        "ewma": lambda z: ewma(z, lam, L),
    }
    scenarios = [("score", t, 1.0, f"tilt={t:g}") for t in tilts]
    scenarios += [("calibration", 0.0, r, f"odds_ratio={r:g}") for r in odds_ratios]
    pool = np.asarray(pool_pd, float)
    pool_logit = logit(pool)
    rows = []
    for statistic, tilt, ratio, label in scenarios:
        weights = np.exp(tilt * (pool_logit - pool_logit.mean()))
        true_pd = pool * ratio / (1 - pool + pool * ratio)
        shifted_rate = float(np.sum(weights * true_pd) / weights.sum())
        stream = portfolio_stream(
            reference_pd,
            pool_pd,
            horizon,
            batch_size,
            tilt=tilt,
            odds_ratio=ratio,
            statistic=statistic,
        )
        for result in simulate_run_lengths(charts, stream, n_sim, seed, label):
            rows.append(
                {
                    "statistic": statistic,
                    "default_rate_after": shifted_rate,
                    **result.__dict__,
                }
            )
    return pd.DataFrame(rows)


def holdout_pd(df: pd.DataFrame, seed: int = 0, test_size: float = 0.5) -> np.ndarray:
    """PDs of a logistic model on a stratified holdout, used as the pool."""
    from sklearn.model_selection import train_test_split

    from credit_risk.features.engineering import build_xy
    from credit_risk.models.train import build_pipeline

    X, y = build_xy(df)
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    model = build_pipeline(random_state=seed).fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]
