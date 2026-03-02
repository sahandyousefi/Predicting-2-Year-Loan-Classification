import numpy as np
import pytest
from scipy.special import expit, logit

from credit_risk.config import CostConfig
from credit_risk.evaluation.thresholds import breakeven_pd
from credit_risk.portfolio.pricing import (
    POLICIES,
    ApplicantMarket,
    PriceTest,
    ResponseModel,
    fit_response,
    margins_by_risk,
    offer_profit,
    policy_result,
    price_offers,
    pricing_study,
    run_price_test,
)

COST = CostConfig(lgd=0.45, ead=1.0, margin=0.08)


@pytest.fixture(scope="module")
def pds():
    return expit(np.random.default_rng(0).normal(-2.2, 1.0, size=3000))


def true_response(market: ApplicantMarket) -> ResponseModel:
    return ResponseModel(market.take_up_rate, market.taker_pd, np.nan)


def test_offer_at_the_break_even_pd_earns_nothing():
    cutoff = breakeven_pd(COST)
    assert offer_profit(0.7, cutoff, COST.margin, COST) == pytest.approx(0)
    assert offer_profit(0.5, 0.1, 0.08, COST) == pytest.approx(
        0.5 * (0.9 * 0.08 - 0.1 * 0.45)
    )


def test_score_stays_calibrated_for_applicants():
    market = ApplicantMarket(hidden_risk=1.2)
    u = np.random.default_rng(1).normal(size=400_000)
    for p in (0.02, 0.1, 0.4):
        assert market.default_proba(p, u).mean() == pytest.approx(p, rel=0.02)


def test_market_curves_match_simulation():
    market = ApplicantMarket(selection=1.5)
    n = 400_000
    test = run_price_test(np.full(n, 0.1), market, margin_range=(0.15, 0.15 + 1e-9))
    assert test.taken.mean() == pytest.approx(market.take_up_rate(0.15, 0.1), abs=0.004)
    assert test.default[test.taken].mean() == pytest.approx(
        market.taker_pd(0.15, 0.1), abs=0.006
    )
    assert np.isnan(test.default[~test.taken]).all()


def test_taker_pd_rises_with_the_margin_only_under_selection():
    margins = np.array([0.02, 0.1, 0.2, 0.3])
    adverse = ApplicantMarket(selection=1.0).taker_pd(margins, 0.1)
    assert (np.diff(adverse) > 0).all() and adverse[0] > 0.1
    neutral = ApplicantMarket(selection=0.0).taker_pd(margins, 0.1)
    assert neutral == pytest.approx(0.1, abs=1e-4)


def test_fit_recovers_the_response(pds):
    market = ApplicantMarket(selection=0.0, hidden_risk=0.0)
    sample = np.random.default_rng(2).choice(pds, size=60_000)
    fitted = fit_response(run_price_test(sample, market))
    grid = np.array([0.05, 0.1, 0.2])
    assert fitted.take_up(grid, 0.1) == pytest.approx(
        market.take_up_rate(grid, 0.1), abs=0.02
    )
    assert fitted.taker_pd(0.1, 0.1) == pytest.approx(0.1, abs=0.01)
    assert abs(fitted.margin_effect_on_default) < 1.0
    selected = fit_response(run_price_test(sample, ApplicantMarket(selection=2.0)))
    assert selected.margin_effect_on_default > 2.0


def test_margins_set_by_the_score_cannot_replace_a_test(pds):
    test = run_price_test(pds, ApplicantMarket())
    formula = 0.1 + 0.02 * logit(pds)
    with pytest.raises(ValueError, match="do not vary"):
        fit_response(PriceTest(pds, formula, test.taken, test.default))


def test_single_margin_is_the_best_margin_and_cutoff(pds):
    truth = true_response(ApplicantMarket())
    grid = np.array([0.06, 0.1, 0.14])
    offers = price_offers(pds, truth, COST, "single margin", grid=grid)
    offered = ~np.isnan(offers)
    assert len(np.unique(offers[offered])) == 1
    assert pds[offered].max() < pds[~offered].min()
    best = policy_result(offers, pds, truth.take_up, truth.taker_pd, COST)["profit"]
    for m in grid:
        for cutoff in np.quantile(pds, np.linspace(0.05, 1, 20)):
            other = np.where(pds <= cutoff, m, np.nan)
            result = policy_result(other, pds, truth.take_up, truth.taker_pd, COST)
            assert result["profit"] <= best + 1e-12


def test_risk_based_margins_beat_every_other_policy(pds):
    truth = true_response(ApplicantMarket(selection=1.0))
    profit = {
        policy: policy_result(
            price_offers(pds, truth, COST, policy),
            pds,
            truth.take_up,
            truth.taker_pd,
            COST,
        )["profit"]
        for policy in POLICIES
    }
    best = profit.pop("risk-based")
    assert all(best > other for other in profit.values())


def test_margin_limit_lowers_approvals(pds):
    truth = true_response(ApplicantMarket())
    free = price_offers(pds, truth, COST)
    capped = price_offers(pds, truth, COST, max_margin=0.12)
    assert np.nanmax(capped) <= 0.12
    assert np.isnan(capped).sum() > np.isnan(free).sum()
    with pytest.raises(ValueError, match="max_margin"):
        price_offers(pds, truth, COST, max_margin=0.001)


def test_no_offer_is_made_when_every_loan_loses():
    truth = true_response(ApplicantMarket())
    offers = price_offers(np.full(5, 0.8), truth, COST)
    assert np.isnan(offers).all()
    result = policy_result(offers, np.full(5, 0.8), truth.take_up, truth.taker_pd, COST)
    assert result["profit"] == 0.0


def test_ignoring_selection_promises_more_than_it_earns():
    table = pricing_study(COST, selection=(2.0,), n=2000, n_test=8000, repeats=3)
    table = table.set_index("policy")
    naive, aware = table.loc["risk-based, selection ignored"], table.loc["risk-based"]
    assert naive["planned"] > 1.5 * naive["profit"]
    assert aware["planned"] == pytest.approx(aware["profit"], rel=0.15)
    assert aware["profit"] > naive["profit"]
    assert (table["of_best"] <= 1.001).all()


def test_low_risk_applicants_pay_less_under_risk_based_margins():
    table = margins_by_risk(COST, n=3000).set_index(["policy", "pd_fifth"])
    single, priced = table.loc["single margin"], table.loc["risk-based"]
    assert priced.loc[1, "margin_booked"] < single.loc[1, "margin_booked"]
    assert priced["margin_booked"].is_monotonic_increasing
    assert priced["approved"].sum() > single["approved"].sum()


def test_invalid_arguments(pds):
    with pytest.raises(ValueError, match="take_up"):
        ApplicantMarket(take_up=1.0)
    with pytest.raises(ValueError, match="price_slope"):
        ApplicantMarket(price_slope=0.0)
    with pytest.raises(ValueError, match="policy"):
        price_offers(pds, true_response(ApplicantMarket()), COST, "other")
