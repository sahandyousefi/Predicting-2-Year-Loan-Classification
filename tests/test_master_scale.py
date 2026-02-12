import numpy as np
import pytest
from scipy.stats import binomtest

from credit_risk.portfolio.master_scale import (
    MasterScale,
    binomial_pvalue,
    geometric_scale,
    grade_report,
    is_monotonic,
    jeffreys_pvalue,
)


def _calibrated(n=40000, seed=0):
    rng = np.random.default_rng(seed)
    p = np.clip(np.exp(rng.normal(-3.5, 1.2, n)), 1e-4, 0.99)
    return rng.binomial(1, p), p


def test_geometric_scale_bounds_and_assignment():
    scale = geometric_scale(8, 0.001, 0.4)
    assert len(scale.labels) == 8
    assert scale.upper[0] == pytest.approx(0.001)
    assert scale.upper[-2] == pytest.approx(0.4)
    ratios = np.diff(np.log(scale.upper[:-1]))
    assert ratios == pytest.approx(np.full(6, ratios[0]))
    idx = scale.assign([0.0, 0.001, 0.0011, 0.5, 1.0])
    assert list(idx) == [0, 0, 1, 7, 7]
    assert scale.grade([0.0005])[0] == "G01"


def test_scale_validation():
    with pytest.raises(ValueError):
        MasterScale(labels=("A", "B"), upper=(0.5, 0.9))
    with pytest.raises(ValueError):
        MasterScale(labels=("A", "B"), upper=(0.5, 0.4))
    with pytest.raises(ValueError):
        geometric_scale(5, 0.2, 0.1)


def test_pvalues_match_scipy_and_order():
    assert binomial_pvalue(7, 200, 0.02) == pytest.approx(
        binomtest(7, 200, 0.02, alternative="greater").pvalue
    )
    # More defaults give stronger evidence of underestimation.
    assert jeffreys_pvalue(12, 200, 0.02) < jeffreys_pvalue(4, 200, 0.02)
    assert np.isnan(jeffreys_pvalue(0, 0, 0.02))


def test_calibrated_pds_pass_and_rates_are_monotonic():
    y, p = _calibrated()
    report = grade_report(y, p, geometric_scale(8, 0.003, 0.3))
    assert report["n"].sum() == len(y)
    assert report["share"].sum() == pytest.approx(1.0)
    assert is_monotonic(report, min_n=200)
    populated = report[report["n"] >= 200]
    assert (populated["jeffreys_p"] > 0.001).all()


def test_underestimated_pds_are_rejected():
    y, p = _calibrated(seed=1)
    report = grade_report(y, p / 2, geometric_scale(8, 0.003, 0.3))
    populated = report[report["n"] >= 500]
    assert populated["reject_jeffreys"].all()
    assert populated["reject_binomial"].all()


def test_empty_grades_are_kept():
    report = grade_report([0, 1], [0.01, 0.02], geometric_scale(5, 0.001, 0.3))
    assert len(report) == 5
    assert (report["n"] == 0).sum() >= 3
    assert not report["reject_jeffreys"].iloc[-1]
