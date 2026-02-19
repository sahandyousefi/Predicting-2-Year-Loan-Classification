import numpy as np
import pytest
from scipy.stats import binom

from credit_risk.cli import main
from credit_risk.evaluation.power import (
    auc_drop_power,
    auc_power_table,
    binomial_power,
    binomial_power_table,
    defaults_for_auc_drop,
    grade_power,
    hanley_mcneil_se,
    obligors_for_binomial,
    simulated_auc_drop_power,
)
from credit_risk.portfolio.master_scale import geometric_scale, grade_report


def test_hanley_mcneil_reference_value():
    # Formula evaluated by hand for A = 0.8 with 50 defaults and 50 non-defaults.
    q1, q2 = 0.8 / 1.2, 2 * 0.64 / 1.8
    expected = np.sqrt((0.16 + 49 * (q1 - 0.64) + 49 * (q2 - 0.64)) / 2500)
    assert hanley_mcneil_se(0.8, 50, 50) == pytest.approx(expected)
    with pytest.raises(ValueError):
        hanley_mcneil_se(1.0, 10, 10)


def test_auc_power_is_alpha_without_drop():
    assert auc_drop_power(0.75, 0.75, 300, 700, alpha=0.05) == pytest.approx(0.05)


def test_auc_power_increases_with_sample_and_drop():
    assert auc_drop_power(0.75, 0.70, 400, 400) > auc_drop_power(0.75, 0.70, 100, 100)
    assert auc_drop_power(0.75, 0.65, 100, 100) > auc_drop_power(0.75, 0.70, 100, 100)


def test_defaults_for_auc_drop_is_minimal():
    n = defaults_for_auc_drop(0.75, 0.70, default_rate=0.2, power=0.8)
    ratio = 0.8 / 0.2
    assert auc_drop_power(0.75, 0.70, n, int(np.ceil(ratio * n))) >= 0.8
    assert auc_drop_power(0.75, 0.70, n - 1, int(np.ceil(ratio * (n - 1)))) < 0.8


def test_simulation_agrees_with_closed_form():
    analytic = auc_drop_power(0.75, 0.70, 200, 400)
    simulated = simulated_auc_drop_power(0.75, 0.70, 200, 400, n_sim=300, seed=1)
    assert abs(analytic - simulated) < 0.08


def test_binomial_power_matches_definition():
    n, pd0, m = 500, 0.02, 1.5
    k = 0
    while binom.sf(k, n, pd0) > 0.05:
        k += 1
    expected = binom.sf(k, n, pd0 * m)
    assert float(binomial_power(n, pd0, m)) == pytest.approx(expected)
    assert float(binomial_power(n, pd0, 1.0)) <= 0.05


def test_obligors_for_binomial_is_first_to_reach_power():
    n = obligors_for_binomial(0.02, 2.0, power=0.8)
    grid = np.arange(1, n + 1)
    powers = binomial_power(grid, 0.02, 2.0)
    assert powers[-1] >= 0.8
    assert np.all(powers[:-1] < 0.8)


def test_obligors_rejects_bad_input():
    with pytest.raises(ValueError):
        obligors_for_binomial(0.02, 1.0)


def test_tables():
    auc = auc_power_table([0.75], [0.02, 0.05], [0.5, 0.05])
    assert len(auc) == 4
    small = auc.set_index(["drop", "default_rate"])
    assert small.loc[(0.05, 0.5), "defaults"] < small.loc[(0.02, 0.5), "defaults"]
    assert (auc["sample"] >= auc["defaults"]).all()
    binomial = binomial_power_table([0.01, 0.1], [1.5, 2.0])
    assert len(binomial) == 4
    assert binomial["obligors"].iloc[0] > binomial["obligors"].iloc[2]


def test_grade_power():
    rng = np.random.default_rng(0)
    pd_hat = rng.uniform(0.001, 0.6, 3000)
    y = rng.random(3000) < pd_hat
    report = grade_report(y, pd_hat, geometric_scale(6, 0.01, 0.4))
    table = grade_power(report, multiplier=2.5)
    assert list(table["grade"]) == list(report["grade"])
    valid = table.dropna(subset=["power"])
    assert ((valid["power"] >= 0) & (valid["power"] <= 1)).all()
    # The last grade has PD above 1 / 2.5, where the alternative is undefined.
    assert np.isnan(table["power"].iloc[-1])


def test_cli_power(capsys):
    code = main(
        [
            "power",
            "--aucs",
            "0.75",
            "--drops",
            "0.05",
            "--default-rates",
            "0.2",
            "--pds",
            "0.05",
            "--multipliers",
            "2",
        ]
    )
    assert code == 0
    assert "Obligors needed" in capsys.readouterr().out
