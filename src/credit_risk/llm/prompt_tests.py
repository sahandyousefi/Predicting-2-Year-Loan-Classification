"""Sample size and early stopping for comparisons of prompt versions.

Two versions run on the same cases, so a comparison rests on the discordant
cases, where one succeeds and the other fails. With ``w`` wins of the new
version among ``m`` discordant cases, the exact McNemar test asks whether
``w`` fits a fair coin. Three questions follow:

* how many cases are needed to detect a given gain in the success rate;
* what happens to the error rate when the test is repeated as results come
  in and the comparison stops at the first significant one;
* how to stop early without that inflation. The evidence is the likelihood
  ratio of a coin with a Beta(a, a) bias against a fair coin,

      E_m = 2^m B(a + w, a + m - w) / B(a, a),

  a martingale under equal success rates. The probability that it ever
  reaches ``1 / alpha`` is at most ``alpha``, whatever the number of looks
  (Ville's inequality; Robbins, 1970; Johari et al., 2022).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import betaln
from scipy.stats import binom

# Concentration of the alternative around a fair coin. Larger values favour
# small differences; 5 has most of its mass on win shares from 0.2 to 0.8.
CONCENTRATION = 5.0


def critical_wins(m, alpha: float = 0.05) -> np.ndarray:
    """Smallest count of wins or losses at which the exact test rejects.

    Returns ``m + 1`` where no outcome of ``m`` discordant cases can reject.
    """
    m = np.asarray(m, dtype=int)
    # isf(q) is the smallest k with P(X > k) <= q, so k + 1 wins reject.
    return np.minimum(binom.isf(alpha / 2, m, 0.5).astype(int) + 1, m + 1)


def _win_share(gain: float, discordance: float) -> float:
    if not 0 < discordance <= 1:
        raise ValueError("discordance must be in (0, 1]")
    if abs(gain) > discordance:
        raise ValueError("the gain cannot exceed the discordant share")
    return (discordance + gain) / (2 * discordance)


def mcnemar_power(
    n: int, gain: float, discordance: float, alpha: float = 0.05
) -> float:
    """Power of the two-sided exact McNemar test on ``n`` cases.

    Parameters
    ----------
    n
        Cases on which both versions run.
    gain
        Success rate of the new version minus that of the old one.
    discordance
        Share of cases on which the two versions differ in success.
    alpha
        Two-sided level.
    """
    share = _win_share(gain, discordance)
    m = np.arange(n + 1)
    k = critical_wins(m, alpha)
    reject = binom.sf(k - 1, m, share) + binom.cdf(m - k, m, share)
    return float(binom.pmf(m, n, discordance) @ reject)


def cases_needed(
    gain: float,
    discordance: float,
    power: float = 0.8,
    alpha: float = 0.05,
    limit: int = 200_000,
) -> int:
    """Smallest number of cases from a search that reaches ``power``.

    The exact power is not monotone in ``n`` because the test is discrete; the
    bisection returns a value at which the target is met and just below which
    it is not.
    """
    if gain == 0:
        raise ValueError("a gain of zero cannot be detected")
    low, high = 0, 16
    while mcnemar_power(high, gain, discordance, alpha) < power:
        low, high = high, 2 * high
        if high > limit:
            raise ValueError(f"more than {limit} cases are needed")
    while high - low > 1:
        mid = (low + high) // 2
        if mcnemar_power(mid, gain, discordance, alpha) < power:
            low = mid
        else:
            high = mid
    return high


def log_evidence(wins, losses, concentration: float = CONCENTRATION) -> np.ndarray:
    """Natural logarithm of ``E_m`` for counts of wins and losses."""
    w, x = np.asarray(wins, dtype=float), np.asarray(losses, dtype=float)
    a = concentration
    return (w + x) * np.log(2) + betaln(a + w, a + x) - betaln(a, a)


@dataclass
class SequentialComparison:
    """Running comparison that may be checked after every batch."""

    alpha: float = 0.05
    concentration: float = CONCENTRATION
    cases: int = 0
    wins: int = 0
    losses: int = 0
    peak: float = 0.0

    def update(
        self, old: Sequence[bool] | np.ndarray, new: Sequence[bool] | np.ndarray
    ) -> bool:
        """Add paired outcomes and return whether a difference is established."""
        x, y = np.asarray(old, dtype=bool), np.asarray(new, dtype=bool)
        if x.shape != y.shape:
            raise ValueError("outcomes must be paired")
        self.cases += len(x)
        self.wins += int((~x & y).sum())
        self.losses += int((x & ~y).sum())
        evidence = float(log_evidence(self.wins, self.losses, self.concentration))
        self.peak = max(self.peak, evidence)
        return self.decided

    @property
    def p_value(self) -> float:
        """P-value that stays valid at any stopping time."""
        return float(min(1.0, np.exp(-self.peak)))

    @property
    def decided(self) -> bool:
        return self.p_value <= self.alpha

    @property
    def verdict(self) -> str:
        if not self.decided:
            return "no difference shown"
        return "new version better" if self.wins > self.losses else "old version better"


def run_sequential(
    evaluate: Callable[[int, slice], Sequence[bool] | np.ndarray],
    versions: tuple[int, int],
    n_cases: int,
    batch: int = 20,
    alpha: float = 0.05,
) -> SequentialComparison:
    """Evaluate two versions batch by batch and stop once they differ.

    ``evaluate(version, rows)`` returns the success of the version on the
    cases ``rows``. Cases must be in random order, since an early stop sees
    only the first ones.
    """
    if batch < 1:
        raise ValueError("batch must be positive")
    state = SequentialComparison(alpha)
    for start in range(0, n_cases, batch):
        rows = slice(start, min(start + batch, n_cases))
        if state.update(evaluate(versions[0], rows), evaluate(versions[1], rows)):
            break
    return state


def stopping_study(
    gains: Sequence[float] = (0.0, 0.02, 0.05, 0.1),
    discordance: float = 0.15,
    n_cases: int = 1000,
    batch: int = 20,
    alpha: float = 0.05,
    repeats: int = 10_000,
    seed: int = 0,
) -> pd.DataFrame:
    """Error rates and cases used by three ways of running a comparison.

    ``fixed`` applies the McNemar test once to all cases, ``repeated`` applies
    it after every batch and stops at the first rejection, and ``sequential``
    stops when the evidence reaches ``1 / alpha``. For a gain of zero the
    rejection rate is the false positive rate.
    """
    looks = np.arange(batch, n_cases + 1, batch)
    if len(looks) == 0 or looks[-1] != n_cases:
        raise ValueError("n_cases must be a multiple of batch")
    rng = np.random.default_rng(seed)
    rows = []
    for gain in gains:
        share = _win_share(gain, discordance)
        differ = rng.binomial(batch, discordance, size=(repeats, len(looks)))
        won = rng.binomial(differ, share)
        m, w = differ.cumsum(axis=1), won.cumsum(axis=1)
        exact = np.maximum(w, m - w) >= critical_wins(m, alpha)
        evidence = log_evidence(w, m - w) >= -np.log(alpha)
        for name, hit in (
            ("fixed", np.pad(exact[:, -1:], ((0, 0), (len(looks) - 1, 0)))),
            ("repeated", exact),
            ("sequential", evidence),
        ):
            rejected = hit.any(axis=1)
            stop = np.where(rejected, hit.argmax(axis=1), len(looks) - 1)
            at_stop = np.arange(repeats), stop
            worse = rejected & (2 * w[at_stop] < m[at_stop])
            rows.append(
                {
                    "gain": gain,
                    "rule": name,
                    "rejected": rejected.mean(),
                    "wrong_direction": worse.mean() if gain > 0 else np.nan,
                    "mean_cases": looks[stop].mean(),
                    "median_cases": np.median(looks[stop]),
                }
            )
    return pd.DataFrame(rows)


def sample_size_table(
    gains: Sequence[float] = (0.01, 0.02, 0.05, 0.1),
    discordances: Sequence[float] = (0.05, 0.1, 0.2),
    power: float = 0.8,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Cases needed by gain in success rate and discordant share."""
    rows = []
    for gain in gains:
        row: dict[str, float] = {"gain": gain}
        for d in discordances:
            row[f"discordance_{d:g}"] = (
                cases_needed(gain, d, power, alpha) if gain <= d else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)
