"""Risk-based pricing when the applicant can decline the offer.

A cut-off rule holds the margin fixed and asks whom to approve. Here the
margin :math:`m` is part of the decision. An offer to an applicant with PD
:math:`p` earns, per unit of requested lending,

.. math::

    \\Pi(m, p) = a(m, p)\\,\\{m - (m + \\mathrm{LGD})\\,q(m, p)\\},

where :math:`a` is the probability that the applicant takes the offer and
:math:`q` the PD of those who do. A higher margin earns more per loan and is
taken less often. It can also change who takes it: applicants with few other
offers accept a price that others refuse, and if they are riskier than their
score says, :math:`q(m, p) > p` and the difference grows with the margin
(Stiglitz and Weiss, 1981). Ignoring this overstates the profit of high
margins.

Both :math:`a` and :math:`q` are fitted by logistic regression on a price
test, in which the margin offered at equal score is random. Past prices set
by a formula on the score cannot replace it, since price and risk then move
together.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.config import CostConfig
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.features.engineering import build_xy
from credit_risk.models.linear import make_logistic

POLICIES = (
    "single margin",
    "cost plus",
    "risk-based, selection ignored",
    "risk-based",
)
DEFAULT_GRID = np.round(np.arange(0.01, 0.4001, 0.005), 4)
Curve = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _nodes(n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature points and weights of a standard normal variable."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / w.sum()


@lru_cache
def _centre_table(hidden_risk: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean log-odds over the hidden trait against the log-odds at ``u = 0``."""
    x, w = _nodes()
    centre = np.linspace(-12, 12, 481)
    return logit(expit(centre[:, None] + hidden_risk * x) @ w), centre


@dataclass(frozen=True)
class ApplicantMarket:
    """Simulated response of applicants to a margin.

    A hidden standard normal trait ``u``, such as refusals by other lenders,
    raises the log-odds of default by ``hidden_risk * u`` and those of taking
    the offer by ``selection * u``. The PD given the score is unaffected, so
    the score stays calibrated for applicants.

    Parameters
    ----------
    take_up : float
        Probability that an applicant with a PD of ``pd_ref`` takes an offer
        at ``margin_ref``, for ``u = 0``.
    price_slope : float
        Fall in the log-odds of take-up per unit of margin.
    risk_slope : float
        Rise in the log-odds of take-up per unit of PD log-odds: risky
        applicants have fewer alternatives.
    """

    take_up: float = 0.5
    margin_ref: float = 0.08
    pd_ref: float = 0.1
    price_slope: float = 25.0
    risk_slope: float = 0.8
    hidden_risk: float = 0.8
    selection: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.take_up < 1 or not 0 < self.pd_ref < 1:
            raise ValueError("take_up and pd_ref must be in (0, 1)")
        if self.price_slope <= 0 or self.hidden_risk < 0:
            raise ValueError("price_slope must be positive, hidden_risk non-negative")

    def accept_proba(self, margin, pd_hat, u) -> np.ndarray:
        risk = logit(pd_hat) - logit(self.pd_ref)
        price = np.asarray(margin) - self.margin_ref
        return expit(
            logit(self.take_up)
            + self.risk_slope * risk
            - self.price_slope * price
            + self.selection * np.asarray(u)
        )

    def default_proba(self, pd_hat, u) -> np.ndarray:
        """PD given the score and the hidden trait, with mean ``pd_hat``."""
        z = logit(np.asarray(pd_hat, dtype=float))
        centre = np.interp(z, *_centre_table(self.hidden_risk))
        return expit(centre + self.hidden_risk * np.asarray(u))

    def take_up_rate(self, margin, pd_hat) -> np.ndarray:
        """Probability that an offer is taken, given the score."""
        x, w = _nodes()
        m, p = np.broadcast_arrays(np.asarray(margin, float), np.asarray(pd_hat, float))
        return self.accept_proba(m[..., None], p[..., None], x) @ w

    def taker_pd(self, margin, pd_hat) -> np.ndarray:
        """PD of the applicants who take the offer, given the score."""
        x, w = _nodes()
        m, p = np.broadcast_arrays(np.asarray(margin, float), np.asarray(pd_hat, float))
        a = self.accept_proba(m[..., None], p[..., None], x)
        return ((a * self.default_proba(p[..., None], x)) @ w) / (a @ w)


def offer_profit(take_up, taker_pd, margin, cost: CostConfig) -> np.ndarray:
    """Expected profit of an offer per unit of requested lending."""
    m = np.asarray(margin)
    return cost.ead * take_up * (m - (m + cost.lgd) * taker_pd)


@dataclass(frozen=True)
class PriceTest:
    """Offers with random margins and what became of them."""

    pd_hat: np.ndarray
    margin: np.ndarray
    taken: np.ndarray
    default: np.ndarray


def run_price_test(
    pd_hat,
    market: ApplicantMarket,
    margin_range: tuple[float, float] = (0.02, 0.3),
    seed: int = 0,
) -> PriceTest:
    """Offer each applicant a margin drawn uniformly from a range.

    ``default`` is missing for offers that were not taken.
    """
    rng = np.random.default_rng([seed, 354])
    p = np.asarray(pd_hat, dtype=float)
    u = rng.normal(size=len(p))
    margin = rng.uniform(*margin_range, size=len(p))
    taken = rng.uniform(size=len(p)) < market.accept_proba(margin, p, u)
    default = (rng.uniform(size=len(p)) < market.default_proba(p, u)).astype(float)
    return PriceTest(p, margin, taken, np.where(taken, default, np.nan))


@dataclass(frozen=True)
class ResponseModel:
    """Fitted take-up and PD of takers as functions of margin and score."""

    take_up: Curve
    taker_pd: Curve
    margin_effect_on_default: float


def fit_response(test: PriceTest) -> ResponseModel:
    """Fit take-up and the PD of takers on a price test.

    Both are logistic in the log-odds of the PD and the margin. The margin
    coefficient of the second measures adverse selection: at equal score, the
    margin has no other way to be related to default in this model.
    """
    z = logit(test.pd_hat)
    fit = np.polyfit(z, test.margin, 3)
    residual = test.margin - np.polyval(fit, z)
    if residual.std() < 0.1 * test.margin.std() or test.margin.std() == 0:
        raise ValueError("margins do not vary at equal score; take-up needs a test")

    def design(margin, pd_hat) -> np.ndarray:
        m, p = np.broadcast_arrays(np.asarray(margin, float), np.asarray(pd_hat, float))
        return np.column_stack([logit(p).ravel(), m.ravel()])

    X = design(test.margin, test.pd_hat)
    models = []
    for rows, target in (
        (np.ones(len(z), bool), test.taken),
        (test.taken, test.default),
    ):
        model = make_pipeline(StandardScaler(), make_logistic(C=1e4, class_weight=None))
        models.append(model.fit(X[rows], target[rows].astype(int)))

    def curve(model) -> Curve:
        def predict(margin, pd_hat) -> np.ndarray:
            shape = np.broadcast_shapes(np.shape(margin), np.shape(pd_hat))
            return model.predict_proba(design(margin, pd_hat))[:, 1].reshape(shape)

        return predict

    scaler, logistic = models[1][0], models[1][1]
    return ResponseModel(
        take_up=curve(models[0]),
        taker_pd=curve(models[1]),
        margin_effect_on_default=float(logistic.coef_[0, 1] / scaler.scale_[1]),
    )


def _score_grid(pd_hat: np.ndarray, size: int = 200) -> np.ndarray:
    low, high = logit(pd_hat.min()), logit(pd_hat.max())
    return expit(np.linspace(low, high, size))


def _best_margins(
    pd_hat: np.ndarray,
    take_up: Curve,
    taker_pd: Curve,
    cost: CostConfig,
    grid: np.ndarray,
) -> np.ndarray:
    """Margin with the highest modeled profit; missing where none is positive."""
    scores = _score_grid(pd_hat)
    m, p = grid[None, :], scores[:, None]
    profit = offer_profit(take_up(m, p), taker_pd(m, p), m, cost)
    best = profit.argmax(axis=1)
    margin = np.where(profit.max(axis=1) > 0, grid[best], np.nan)
    nearest = np.abs(logit(pd_hat)[:, None] - logit(scores)[None, :]).argmin(axis=1)
    return margin[nearest]


def price_offers(
    pd_hat,
    response: ResponseModel,
    cost: CostConfig,
    policy: str = "risk-based",
    grid: np.ndarray | None = None,
    max_margin: float | None = None,
) -> np.ndarray:
    """Margin offered to each applicant, missing for a decline.

    Parameters
    ----------
    pd_hat : array-like
        Calibrated PDs of the applicants.
    response : ResponseModel
        Take-up and PD of takers from :func:`fit_response`.
    cost : CostConfig
        LGD and EAD; the margin of the configuration is not used.
    policy : str
        - *single margin*: one margin for all and a PD cut-off, both chosen
          for the highest profit;
        - *cost plus*: the margin at which a loan earns a fixed expected
          profit at the PD of the score, with the best such profit;
        - *risk-based, selection ignored*: the best margin at each PD if
          takers had the PD of applicants;
        - *risk-based*: the best margin with the fitted PD of takers.
    max_margin : float or None
        Legal or internal limit on the margin.
    """
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    p = np.asarray(pd_hat, dtype=float)
    g = DEFAULT_GRID if grid is None else np.asarray(grid, dtype=float)
    if max_margin is not None:
        g = g[g <= max_margin + 1e-12]
    if len(g) == 0:
        raise ValueError("no margin of the grid is below max_margin")
    if policy == "risk-based":
        return _best_margins(p, response.take_up, response.taker_pd, cost, g)
    if policy == "risk-based, selection ignored":

        def same_pd(margin, pd_hat) -> np.ndarray:
            return np.broadcast_arrays(margin, pd_hat)[1]

        return _best_margins(p, response.take_up, same_pd, cost, g)

    def modeled(margin: np.ndarray) -> np.ndarray:
        return offer_profit(
            response.take_up(margin, p), response.taker_pd(margin, p), margin, cost
        )

    best, best_profit = np.full(len(p), np.nan), 0.0
    if policy == "single margin":
        order = np.argsort(p)
        for m in g:
            running = np.cumsum(modeled(np.full(len(p), m))[order])
            k = int(running.argmax())
            if running[k] > best_profit:
                best_profit = float(running[k])
                best = np.where(p <= p[order[k]], m, np.nan)
        return best
    for target in np.arange(0.0, 0.1501, 0.005):
        margin = (cost.lgd * p + target) / (1 - p)
        offered = margin <= g.max()
        total = float(modeled(np.minimum(margin, g.max()))[offered].sum())
        if total > best_profit:
            best_profit, best = total, np.where(offered, margin, np.nan)
    return best


def policy_result(
    margin, pd_hat, take_up: Curve, taker_pd: Curve, cost: CostConfig
) -> dict[str, float]:
    """Expected outcome of a set of offers under given response curves."""
    m, p = np.asarray(margin, dtype=float), np.asarray(pd_hat, dtype=float)
    offered = ~np.isnan(m)
    if not offered.any():
        return {"approved": 0.0, "booked": 0.0, "profit": 0.0}
    a = take_up(m[offered], p[offered])
    q = taker_pd(m[offered], p[offered])
    return {
        "approved": float(offered.mean()),
        "booked": float(a.sum() / len(p)),
        "margin_booked": float(np.average(m[offered], weights=a)),
        "applicant_pd": float(np.average(p[offered], weights=a)),
        "taker_pd": float(np.average(q, weights=a)),
        "profit": float(offer_profit(a, q, m[offered], cost).sum() / len(p)),
    }


def applicant_pds(n: int, base_rate: float = 0.15, seed: int = 0) -> np.ndarray:
    """PDs of synthetic applicants from a logistic model fitted on others."""
    train = make_synthetic(SyntheticSpec(n=20000, base_rate=base_rate, seed=seed))
    X, y = build_xy(train)
    model = make_pipeline(StandardScaler(), make_logistic(class_weight=None)).fit(X, y)
    new = make_synthetic(SyntheticSpec(n=n, base_rate=base_rate, seed=seed + 1))
    p = model.predict_proba(build_xy(new)[0])[:, 1]
    return np.clip(p, 1e-4, 1 - 1e-4)


def pricing_study(
    cost: CostConfig,
    selection: Sequence[float] = (0.0, 1.0, 2.0),
    n_test: int = 10000,
    n: int = 10000,
    max_margin: float | None = None,
    repeats: int = 20,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare pricing policies learned from a price test on new applicants.

    For each strength of adverse selection, take-up and the PD of takers are
    fitted on ``n_test`` random offers, every policy prices the same ``n``
    applicants, and the offers are valued with the true response.

    Returns
    -------
    DataFrame
        Means over the repeats by strength and policy. ``planned`` is the
        profit per applicant that the policy's own model predicts and
        ``profit`` the true one; ``of_best`` divides the latter by the profit
        of risk-based margins set with the true response.
    """
    p = applicant_pds(n, seed=seed)
    pool = applicant_pds(200_000, seed=seed + 50)
    rows = []
    for strength in selection:
        market = ApplicantMarket(selection=strength)
        truth = ResponseModel(market.take_up_rate, market.taker_pd, np.nan)
        ideal = price_offers(p, truth, cost, max_margin=max_margin)
        best = policy_result(ideal, p, truth.take_up, truth.taker_pd, cost)["profit"]
        rng = np.random.default_rng([seed, 35])
        for r in range(repeats):
            tested = rng.choice(pool, size=n_test, replace=False)
            response = fit_response(run_price_test(tested, market, seed=seed + r))
            for policy in POLICIES:
                offers = price_offers(p, response, cost, policy, max_margin=max_margin)
                assumed: Curve = (
                    (lambda m, q: np.broadcast_arrays(m, q)[1])
                    if policy == "risk-based, selection ignored"
                    else response.taker_pd
                )
                planned = policy_result(offers, p, response.take_up, assumed, cost)
                actual = policy_result(offers, p, truth.take_up, truth.taker_pd, cost)
                rows.append(
                    {
                        "selection": strength,
                        "policy": policy,
                        **actual,
                        "planned": planned["profit"],
                        "of_best": actual["profit"] / best,
                    }
                )
    table = pd.DataFrame(rows)
    return table.groupby(["selection", "policy"], sort=False).mean().reset_index()


def margins_by_risk(
    cost: CostConfig,
    market: ApplicantMarket | None = None,
    n: int = 10000,
    max_margin: float | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Approval, margin and profit by PD fifth with the true response."""
    market = market or ApplicantMarket()
    truth = ResponseModel(market.take_up_rate, market.taker_pd, np.nan)
    p = applicant_pds(n, seed=seed)
    fifth = pd.qcut(p, 5, labels=False)
    rows = []
    for policy in ("single margin", "risk-based"):
        offers = price_offers(p, truth, cost, policy, max_margin=max_margin)
        for k in range(5):
            part = fifth == k
            result = policy_result(
                offers[part], p[part], truth.take_up, truth.taker_pd, cost
            )
            rows.append(
                {
                    "policy": policy,
                    "pd_fifth": k + 1,
                    "mean_pd": float(p[part].mean()),
                    **result,
                }
            )
    return pd.DataFrame(rows)
