import numpy as np
import pytest

from credit_risk.cli import main
from credit_risk.evaluation.emp import (
    EMPParams,
    emp_table,
    expected_maximum_profit,
    roc_hull,
)


def brute_force(y, p, params, prior=None, grid=20000):
    y = np.asarray(y)
    pi1 = y.mean() if prior is None else prior
    pi0 = 1 - pi1
    order = np.argsort(-p, kind="mergesort")
    r1 = np.r_[0, np.cumsum(y[order])] / y.sum()
    r0 = np.r_[0, np.cumsum(1 - y[order])] / (1 - y).sum()
    keep = np.r_[True, np.r_[p[order][1:] != p[order][:-1], True]]
    r0, r1 = r0[keep], r1[keep]
    lam = (np.arange(grid) + 0.5) / grid
    profit = np.max(lam[:, None] * pi1 * r1 - params.roi * pi0 * r0, axis=1)
    at_one = np.max(pi1 * r1 - params.roi * pi0 * r0)
    return (1 - params.p0 - params.p1) * profit.mean() + params.p1 * at_one


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.3, size=1500)
    p = 1 / (1 + np.exp(-(1.2 * y + rng.normal(size=y.size) - 1)))
    return y, np.round(p, 2)


def test_matches_brute_force_with_ties(sample):
    y, p = sample
    params = EMPParams()
    exact = expected_maximum_profit(y, p, params).emp
    assert exact == pytest.approx(brute_force(y, p, params), abs=1e-6)
    shifted = expected_maximum_profit(y, p, params, prior=0.08).emp
    assert shifted == pytest.approx(brute_force(y, p, params, 0.08), abs=1e-6)


def test_perfect_and_uninformative_models():
    y = np.array([0] * 70 + [1] * 30)
    params = EMPParams(p0=0.5, p1=0.2, roi=0.2)
    perfect = expected_maximum_profit(y, y.astype(float), params)
    assert perfect.emp == pytest.approx(0.3 * (0.3 / 2 + 0.2))
    assert perfect.rejection_rate == pytest.approx(0.3 * 0.5)
    flat = expected_maximum_profit(y, np.full(100, 0.3), params)
    # Rejecting everyone pays when the loss fraction exceeds roi * pi0 / pi1.
    t = 0.2 * 0.7 / 0.3
    expected = 0.3 * (0.3 * (1 - t**2) / 2 - 0.14 * (1 - t)) + 0.2 * (0.3 - 0.14)
    assert flat.emp == pytest.approx(expected)


def test_hull_is_concave_and_spans_the_square(sample):
    r0, r1 = roc_hull(*sample)
    assert (r0[0], r1[0], r0[-1], r1[-1]) == (0, 0, 1, 1)
    d0, d1 = np.diff(r0), np.diff(r1)
    # Successive edges turn clockwise: the hull is concave.
    assert np.all(d0[:-1] * d1[1:] - d1[:-1] * d0[1:] < 0)


def test_emp_is_invariant_to_increasing_transforms(sample):
    y, p = sample
    a = expected_maximum_profit(y, p).emp
    assert expected_maximum_profit(y, np.log(p + 0.01) * 3).emp == pytest.approx(a)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        EMPParams(p0=0.8, p1=0.3)
    with pytest.raises(ValueError):
        expected_maximum_profit([0, 0], [0.1, 0.2])
    with pytest.raises(ValueError):
        expected_maximum_profit([0, 1], [0.1, 0.2], prior=1.0)


def test_table_ranks_and_pairs(sample):
    y, p = sample
    rng = np.random.default_rng(1)
    noisy = p + rng.normal(scale=0.3, size=p.size)
    table = emp_table({"good": p, "noisy": noisy}, y, n_boot=100)
    assert list(table["model"]) == ["good", "noisy"]
    best = table.iloc[0]
    assert best["emp_diff_vs_best"] == 0 and best["diff_ci_high"] == 0
    assert table.iloc[1]["diff_ci_high"] < 0
    assert list(table["rank_emp"]) == [1, 2]


def test_cli(tmp_path, capsys):
    data = tmp_path / "s.csv"
    main(["synthesize", str(data), "--n", "800"])
    out = tmp_path / "out"
    args = ["emp", "--data", str(data), "--output-dir", str(out), "--n-boot", "50"]
    assert main([*args, "--models", "logistic", "scorecard", "--prior", "0.1"]) == 0
    assert (out / "emp.csv").exists()
    assert "rank_emp" in capsys.readouterr().out
