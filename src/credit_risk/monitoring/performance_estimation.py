"""Performance of a PD model on applicants whose outcomes are not known yet.

With a two-year outcome window, the AUC of this month's applicants can be
computed in two years. If the PDs are calibrated for these applicants, however,
they already determine the distribution of every metric. With
:math:`y_i \\sim \\mathrm{Bernoulli}(p_i)`, the expected default rate is the mean
PD, and the expected AUC is approximately

.. math::

    \\frac{\\sum_{i \\ne j} p_i (1 - p_j)\\,\\{\\mathbb 1(p_i > p_j)
        + \\tfrac12 \\mathbb 1(p_i = p_j)\\}}
        {\\sum_{i \\ne j} p_i (1 - p_j)},

the ratio of the expected numbers of concordant and of all pairs of a default
and a non-default (Bialek et al., 2024). This follows a change in the mix of
applicants. It cannot show a change in the relation between inputs and default,
since nothing observed so far depends on it.

Once outcomes are known, the same figures separate the two causes of a change
in performance: the expected value minus that of the reference sample is the
effect of the mix, and the realized minus the expected value is the part that
the model got wrong.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.config import CostConfig
from credit_risk.data.schema import FEATURES, TARGET
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.evaluation.calibration_selection import PlattCalibrator
from credit_risk.evaluation.thresholds import breakeven_pd
from credit_risk.features.engineering import add_engineered_features, build_xy
from credit_risk.models.linear import make_logistic
from credit_risk.models.persistence import ModelBundle
from credit_risk.validation.adversarial import importance_weights

METRICS = ("auc", "default_rate", "bad_rate_approved", "profit")
SCENARIOS = (
    "no change",
    "higher utilization",
    "no past due payments",
    "higher default odds",
    "weaker relation",
)


def expected_auc(pd_hat) -> float:
    """Expected AUC of calibrated PDs, used as scores and as probabilities."""
    p = np.asarray(pd_hat, dtype=float)
    good = 1.0 - p
    pairs = p.sum() * good.sum()
    own = float((p * good).sum())
    if pairs <= own:
        raise ValueError("the PDs leave no pair of a default and a non-default")
    labels = np.r_[np.ones(len(p)), np.zeros(len(p))]
    auc = roc_auc_score(labels, np.r_[p, p], sample_weight=np.r_[p, good])
    # The weighted AUC pairs every applicant with itself as a tie.
    return float((auc * pairs - 0.5 * own) / (pairs - own))


def realized_performance(
    y_true, pd_hat, approved, cost: CostConfig, sample_weight=None
) -> dict[str, float]:
    """AUC, default rate, bad rate of approvals and profit per applicant."""
    y = np.asarray(y_true, dtype=float)
    ok = np.asarray(approved, dtype=bool)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
    gain = np.where(y == 1, -cost.lgd, cost.margin) * cost.ead
    return {
        "auc": float(roc_auc_score(y, pd_hat, sample_weight=w)),
        "default_rate": float(np.average(y, weights=w)),
        "bad_rate_approved": float(np.average(y[ok], weights=w[ok]))
        if ok.any()
        else float("nan"),
        "profit": float((w * gain * ok).sum() / w.sum()),
    }


def expected_performance(
    pd_hat,
    approved,
    cost: CostConfig,
    n_draws: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Expected metrics of unlabeled applicants with a range for the outcome.

    Parameters
    ----------
    pd_hat : array-like
        PDs calibrated on labeled data.
    approved : array-like of bool
        Decision for each applicant.
    cost : CostConfig
        LGD, EAD and margin of the profit.
    n_draws : int
        Sets of outcomes drawn from the PDs.
    level : float
        Share of drawn metrics inside the range.

    Returns
    -------
    DataFrame
        ``expected``, ``low`` and ``high`` by metric. The range reflects the
        randomness of outcomes given the PDs and not errors of the PDs.
    """
    p = np.asarray(pd_hat, dtype=float)
    ok = np.asarray(approved, dtype=bool)
    n = len(p)
    gain = (cost.margin - (cost.margin + cost.lgd) * p) * cost.ead
    expected = {
        "auc": expected_auc(p),
        "default_rate": float(p.mean()),
        "bad_rate_approved": float(p[ok].mean()) if ok.any() else float("nan"),
        "profit": float(gain[ok].sum() / n),
    }

    rng = np.random.default_rng(seed)
    ranks = rankdata(p)
    draws = np.full((n_draws, len(METRICS)), np.nan)
    for k in range(n_draws):
        y = rng.uniform(size=n) < p
        bad = int(y.sum())
        if 0 < bad < n:
            u = ranks[y].sum() - bad * (bad + 1) / 2
            draws[k, 0] = u / (bad * (n - bad))
        draws[k, 1] = bad / n
        if ok.any():
            bad_ok = int(y[ok].sum())
            draws[k, 2] = bad_ok / ok.sum()
            earned = cost.margin * ok.sum() - (cost.margin + cost.lgd) * bad_ok
            draws[k, 3] = cost.ead * earned / n
    if not ok.any():
        draws[:, 3] = 0.0
    tail = (1.0 - level) / 2
    low, high = np.full(len(METRICS), np.nan), np.full(len(METRICS), np.nan)
    for j in range(len(METRICS)):
        values = draws[~np.isnan(draws[:, j]), j]
        if len(values):
            low[j], high[j] = np.quantile(values, [tail, 1.0 - tail])
    return pd.DataFrame(
        {"expected": [expected[m] for m in METRICS], "low": low, "high": high},
        index=pd.Index(METRICS, name="metric"),
    )


def decompose_change(
    reference: dict[str, float], expected: pd.DataFrame, realized: dict[str, float]
) -> pd.DataFrame:
    """Split the change of each metric into applicant mix and model error.

    ``model_effect`` is material when ``outside_range`` is true: calibrated PDs
    would have produced the realized value only by rare chance.
    """
    rows = []
    for metric in METRICS:
        exp, low, high = expected.loc[metric, ["expected", "low", "high"]]
        value = realized[metric]
        rows.append(
            {
                "metric": metric,
                "reference": reference[metric],
                "expected": exp,
                "realized": value,
                "mix_effect": exp - reference[metric],
                "model_effect": value - exp,
                "outside_range": bool(value < low or value > high),
            }
        )
    return pd.DataFrame(rows)


def density_weights(
    reference: pd.DataFrame, current: pd.DataFrame, seed: int = 0
) -> np.ndarray:
    """Weights that give the reference sample the input mix of the current one."""
    X = pd.concat([reference, current], ignore_index=True)
    domain = np.r_[np.zeros(len(reference), int), np.ones(len(current), int)]
    model = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.05, max_leaf_nodes=15, random_state=seed
    )
    proba = cross_val_predict(model, X, domain, cv=3, method="predict_proba")[:, 1]
    # Clipping at 0.95 would cap the weights of the groups that a pre-screen
    # removes above zero, so the limit is close to one here.
    return importance_weights(
        proba[: len(reference)], len(reference), len(current), clip=0.99
    )


def scenario_sample(name: str, n: int, base_rate: float, seed: int) -> pd.DataFrame:
    """Current applicants with known outcomes under one kind of change.

    Two scenarios change only the mix of applicants and two only the relation
    between inputs and default:

    - *higher utilization*: drawn with weights that rise with utilization;
    - *no past due payments*: a pre-screen that rejects any past due payment;
    - *higher default odds*: the intercept rises so that the default rate
      becomes 1.4 times ``base_rate`` with unchanged inputs;
    - *weaker relation*: the outcome of 30% of applicants is drawn at the base
      rate without regard to their inputs.
    """
    if name not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    rng = np.random.default_rng([seed, 911])
    rate = 1.4 * base_rate if name == "higher default odds" else base_rate
    pool = make_synthetic(SyntheticSpec(n=6 * n, base_rate=rate, seed=seed))
    if name == "higher utilization":
        z = (pool["rev_util"] - pool["rev_util"].mean()) / pool["rev_util"].std()
        w = np.exp(0.8 * z.to_numpy())
        rows = rng.choice(len(pool), size=n, replace=False, p=w / w.sum())
        return pool.iloc[rows].reset_index(drop=True)
    if name == "no past due payments":
        late = pool[["late_30_59", "late_60_89", "late_90"]].sum(axis=1)
        pool = pool[late == 0]
    sample = pool.head(n).reset_index(drop=True)
    if name == "weaker relation":
        cut = rng.uniform(size=n) < 0.3
        noise = (rng.uniform(size=n) < base_rate).astype(int)
        sample[TARGET] = np.where(cut, noise, sample[TARGET])
    return sample


def estimation_study(
    cost: CostConfig,
    scenarios: Sequence[str] = SCENARIOS,
    n: int = 5000,
    n_reference: int = 10000,
    base_rate: float = 0.15,
    repeats: int = 20,
    n_draws: int = 300,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare three forecasts of performance with the realized values.

    An unweighted logistic model is fitted on one sample and calibrated by
    Platt scaling on a labeled reference sample. For a current sample without
    labels, performance is forecast by carrying the reference value forward, by
    weighting the reference sample to the current input mix, and from the PDs.

    Returns
    -------
    DataFrame
        One row per scenario and metric: mean realized value, mean forecasts,
        and ``outside_range``, the share of repeats in which the realized value
        falls outside the 95% range implied by the PDs.
    """
    cutoff = breakeven_pd(cost)
    rows = []
    for r in range(repeats):
        spec = SyntheticSpec(n=2 * n_reference, base_rate=base_rate, seed=seed + r)
        frame = make_synthetic(spec)
        train, ref = frame.iloc[:n_reference], frame.iloc[n_reference:]
        X, y = build_xy(train)
        model = make_pipeline(
            StandardScaler(), make_logistic(C=1.0, class_weight=None)
        ).fit(X, y)
        X_ref, y_ref = build_xy(ref)
        raw_ref = model.predict_proba(X_ref)[:, 1]
        platt = PlattCalibrator().fit(raw_ref, y_ref.to_numpy())
        p_ref = platt.predict(raw_ref)
        carried = realized_performance(y_ref, p_ref, p_ref < cutoff, cost)
        for name in scenarios:
            current = scenario_sample(name, n, base_rate, seed=10_000 + seed + r)
            X_cur, y_cur = build_xy(current)
            p = platt.predict(model.predict_proba(X_cur)[:, 1])
            w = density_weights(ref[FEATURES], current[FEATURES], seed=r)
            weighted = realized_performance(
                y_ref, p_ref, p_ref < cutoff, cost, sample_weight=w
            )
            expected = expected_performance(
                p, p < cutoff, cost, n_draws=n_draws, seed=r
            )
            realized = realized_performance(y_cur, p, p < cutoff, cost)
            change = decompose_change(carried, expected, realized)
            change["weighted"] = change["metric"].map(weighted)
            change.insert(0, "scenario", name)
            rows.append(change)
    table = pd.concat(rows, ignore_index=True)
    table["outside_range"] = table["outside_range"].astype(float)
    columns = ["realized", "reference", "weighted", "expected", "outside_range"]
    grouped = table.groupby(["scenario", "metric"], sort=False)[columns].mean()
    return grouped.rename(columns={"reference": "carried_forward"}).reset_index()


def sample_performance(
    bundle: ModelBundle,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    cost: CostConfig,
    n_draws: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Expected performance of a model bundle on a current sample.

    The bundle's PDs are calibrated by Platt scaling on the labeled reference
    sample, since a model fitted with class weights does not return PDs.
    Decisions use the cut-off of the bundle. With a target column in
    ``current`` the table is that of :func:`decompose_change`, and otherwise it
    holds the reference values and the expected range.
    """

    def score(frame: pd.DataFrame) -> np.ndarray:
        X = add_engineered_features(frame)[bundle.features]
        return bundle.model.predict_proba(X)[:, 1]

    raw_ref, raw = score(reference), score(current)
    y_ref = reference[TARGET].to_numpy()
    platt = PlattCalibrator().fit(raw_ref, y_ref)
    before = realized_performance(y_ref, raw_ref, raw_ref < bundle.threshold, cost)
    approved = raw < bundle.threshold
    expected = expected_performance(
        platt.predict(raw), approved, cost, n_draws=n_draws, seed=seed
    )
    if TARGET in current:
        realized = realized_performance(current[TARGET], raw, approved, cost)
        return decompose_change(before, expected, realized)
    table = expected.reset_index()
    table.insert(1, "reference", table["metric"].map(before))
    return table
