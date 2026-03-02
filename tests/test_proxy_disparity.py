from itertools import product

import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.config import CostConfig
from credit_risk.explain.proxy_disparity import (
    SCENARIOS,
    breakdown_gap,
    disparity_bounds,
    proxy_population,
    proxy_report,
    proxy_study,
    ratio_from_disparity,
    threshold_estimate,
    true_disparity,
    weighted_estimate,
    within_band_gap,
)


@pytest.fixture(scope="module")
def sample():
    """Two proxy values with a planted approval gap of -0.3 within each."""
    rng = np.random.default_rng(0)
    q = rng.choice([0.2, 0.7], size=100_000)
    group = rng.uniform(size=len(q)) < q
    approved = rng.uniform(size=len(q)) < np.where(q == 0.2, 0.7, 0.5) - 0.3 * group
    return approved, q, group


def test_weighted_estimate_by_hand():
    approved, proxy = [1, 0, 1, 1], [0.8, 0.5, 0.2, 0.1]
    expected = (0.8 + 0.2 + 0.1) / 1.6 - (0.2 + 0.8 + 0.9) / 2.4
    assert weighted_estimate(approved, proxy) == pytest.approx(expected)
    assert threshold_estimate(approved, proxy) == pytest.approx(0.5 - 1.0)
    assert np.isnan(threshold_estimate(approved, proxy, cutoff=0.9))


def test_error_of_the_weighted_estimate_is_the_conditional_covariance(sample):
    approved, q, group = sample
    bias = weighted_estimate(approved, q) - true_disparity(approved, group)
    pi = group.mean()
    expected = -(-0.3 * np.mean(q * (1 - q))) / (pi * (1 - pi))
    assert bias == pytest.approx(expected, abs=0.01)
    assert within_band_gap(approved, q, group) == pytest.approx(-0.3, abs=0.01)


def test_bounds_are_attained_by_some_assignment():
    # Two areas of four applicants with half and a quarter in the group: every
    # assignment that agrees with the proxy is enumerated.
    approved = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    proxy = np.array([0.5] * 4 + [0.25] * 4)
    values = [
        true_disparity(approved, np.array(a, bool))
        for a in product([0, 1], repeat=8)
        if sum(a[:4]) == 2 and sum(a[4:]) == 1
    ]
    low, high = disparity_bounds(approved, proxy)
    assert low == pytest.approx(min(values))
    assert high == pytest.approx(max(values))


def test_bounds_narrow_with_the_assumed_gap(sample):
    approved, q, group = sample
    truth = true_disparity(approved, group)
    ranges = [disparity_bounds(approved, q, gap) for gap in (0.0, 0.1, 0.35, 1.0)]
    widths = [high - low for low, high in ranges]
    assert widths == sorted(widths)
    assert ranges[0][0] == pytest.approx(ranges[0][1])
    assert ranges[0][0] == pytest.approx(weighted_estimate(approved, q))
    # The planted gap of 0.3 lies outside the first limit and inside the second.
    assert not ranges[1][0] <= truth <= ranges[1][1]
    assert ranges[2][0] <= truth <= ranges[2][1]


def test_a_perfect_proxy_identifies_the_disparity(sample):
    approved, _, group = sample
    truth = true_disparity(approved, group)
    assert disparity_bounds(approved, group) == pytest.approx((truth, truth))
    assert breakdown_gap(approved, group) == np.inf


def test_sign_is_open_from_the_breakdown_gap(sample):
    approved, q, _ = sample
    gap = breakdown_gap(approved, q)
    assert 0 < gap < 1
    assert disparity_bounds(approved, q, gap - 0.01)[1] < 0
    assert disparity_bounds(approved, q, gap + 0.01)[1] > 0
    assert breakdown_gap([1, 0, 1, 0], [0.3, 0.3, 0.3, 0.3]) == 0.0


def test_ratio_agrees_with_the_group_rates(sample):
    approved, _, group = sample
    ratio = approved[group].mean() / approved[~group].mean()
    value = ratio_from_disparity(
        true_disparity(approved, group), approved.mean(), group.mean()
    )
    assert value == pytest.approx(ratio)


def test_report_has_intervals_around_the_bounds(sample):
    approved, q, _ = sample
    table = proxy_report(approved[:4000], q[:4000], n_boot=50)
    assert len(table) == 5
    assert (table["ci_low"] <= table["low"]).all()
    assert (table["ci_high"] >= table["high"]).all()
    assert table["ratio_low"].iloc[1:].notna().all()


@pytest.mark.parametrize(
    ("approved", "proxy", "message"),
    [
        ([1, 0], [0.5], "same length"),
        ([2, 0], [0.5, 0.5], "0 and 1"),
        ([1, 0], [1.5, 0.5], "probability"),
        ([1, 0], [0.0, 0.0], "empty"),
    ],
)
def test_invalid_inputs(approved, proxy, message):
    with pytest.raises(ValueError, match=message):
        disparity_bounds(approved, proxy)


def test_proxy_is_calibrated_and_has_the_requested_quality():
    frame = proxy_population(50_000, "area only", proxy_r2=0.6, seed=1)
    q, group = frame["proxy"], frame["group"]
    assert group.mean() == pytest.approx(0.2, abs=0.01)
    assert q.var() / (0.2 * 0.8) == pytest.approx(0.6, abs=0.02)
    top = q > 0.8
    assert group[top].mean() == pytest.approx(q[top].mean(), abs=0.01)
    with pytest.raises(ValueError, match="scenario"):
        proxy_population(10, "other")


def test_same_estimate_for_different_disparities():
    table = proxy_study(CostConfig(), proxy_r2=(0.3,), n=10_000, repeats=3)
    table = table.set_index("scenario")
    assert table["weighted"].max() - table["weighted"].min() < 0.02
    assert table["true"].max() - table["true"].min() > 0.15
    assert table.loc["area only", "weighted"] == pytest.approx(
        table.loc["area only", "true"], abs=0.025
    )
    assert (table["covered"] == 1).all()


def test_cli_reads_decisions(tmp_path, capsys, sample):
    approved, q, _ = sample
    path = tmp_path / "decisions.csv"
    frame = pd.DataFrame({"ok": approved[:2000].astype(int), "p": q[:2000]})
    frame.to_csv(path, index=False)
    argv = ["proxy-disparity", str(path), "--approved", "ok", "--n-boot", "20"]
    assert main([*argv, "--proxy", "p"]) == 0
    out = capsys.readouterr().out
    assert "bounds, gap up to 0.2" in out and "sign of the disparity" in out
    with pytest.raises(SystemExit, match="missing columns"):
        main(argv)


def test_scenarios_have_distinct_hidden_gaps():
    gaps = {}
    for name in SCENARIOS:
        frame = proxy_population(20_000, name, seed=2)
        approved = frame["rev_util"] < 0.5
        gaps[name] = within_band_gap(approved, frame["proxy"], frame["group"])
    assert gaps["area only"] == pytest.approx(0, abs=0.03)
    assert gaps["lower within area"] < -0.1 and gaps["higher within area"] > 0.1
