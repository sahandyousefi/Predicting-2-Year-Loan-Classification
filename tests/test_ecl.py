import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.staging import StagingSpec, make_staging_sample
from credit_risk.data.survival import DURATION, EVENT, SurvivalSpec, simulate_survival
from credit_risk.features.engineering import FEATURE_COLUMNS, add_engineered_features
from credit_risk.models.survival import DiscreteTimeHazard
from credit_risk.portfolio.ecl import (
    StagingRule,
    annuity_balance,
    assign_stage,
    conditional_marginal_pd,
    expected_credit_loss,
    stage_summary,
    staging_table,
    threshold_sensitivity,
)
from credit_risk.portfolio.term_structure import PDTermStructure, term_structure


def _flat(h, months=60, n=1):
    return PDTermStructure(np.full((n, months), h), extrapolated_from=months)


def _x(frame):
    return add_engineered_features(frame)[FEATURE_COLUMNS]


@pytest.fixture(scope="module")
def book():
    hist = simulate_survival(SurvivalSpec(n=3000, seed=5)).frame
    model = DiscreteTimeHazard().fit(_x(hist), hist[DURATION], hist[EVENT])
    sample = make_staging_sample(StagingSpec(n=1500, seed=5))
    ts_o = term_structure(model, _x(sample.origination), 60)
    ts_r = term_structure(model, _x(sample.reporting), 60)
    return sample, ts_o, ts_r


def test_annuity_balance_schedule():
    bal = annuity_balance(1000.0, 0.12, 12, np.arange(13))
    assert bal[0] == pytest.approx(1000.0)
    assert bal[-1] == pytest.approx(0.0, abs=1e-9)
    assert (np.diff(bal) < 0).all()
    # Payment equals interest plus principal repaid in every month.
    payment = 1000.0 * 0.01 / (1 - 1.01**-12)
    assert bal[:-1] * 1.01 - payment == pytest.approx(bal[1:])
    assert annuity_balance(1200.0, 0.0, 12, 6) == pytest.approx(600.0)


def test_conditional_marginal_pd_with_constant_hazard():
    ts = _flat(0.02, n=2)
    m = conditional_marginal_pd(ts, [10, 30], [24, 6])
    k = np.arange(1, 25)
    # A constant hazard is memoryless: age does not matter.
    assert m[0] == pytest.approx(0.98 ** (k - 1) * 0.02)
    assert m[1, :6] == pytest.approx(m[0, :6])
    assert (m[1, 6:] == 0).all()
    with pytest.raises(ValueError):
        conditional_marginal_pd(ts, [50], [12])


def test_ecl_closed_form_without_amortization_effects():
    ts = _flat(0.01)
    ecl = expected_credit_loss(ts, [0], [1], [1000.0], [0.0], 0.5)
    assert ecl == pytest.approx(0.01 * 0.5 * 1000.0)
    one_year = expected_credit_loss(ts, [0], [36], [1000.0], [0.12], 0.45, 12)
    life = expected_credit_loss(ts, [0], [36], [1000.0], [0.12], 0.45)
    assert 0 < one_year[0] < life[0]
    short = expected_credit_loss(ts, [0], [6], [1000.0], [0.12], 0.45, 12)
    assert short == pytest.approx(
        expected_credit_loss(ts, [0], [6], [1000.0], [0.12], 0.45)
    )


def test_assign_stage_rules():
    rule = StagingRule(relative=2.0, absolute=0.01)
    stage = assign_stage(
        pd_now=[0.10, 0.004, 0.05, 0.05, 0.30],
        pd_origination=[0.04, 0.001, 0.04, 0.04, 0.05],
        days_past_due=[0, 0, 30, 0, 95],
        rule=rule,
    )
    # Ratio 4 but an increase of 0.003 stays in stage 1.
    assert stage.tolist() == [2, 1, 2, 1, 3]


def test_staging_recovers_deterioration(book):
    sample, ts_o, ts_r = book
    table = staging_table(ts_o, ts_r, sample.loans)
    truth = sample.loans["deteriorated"].astype(bool)
    flagged = table["stage"] >= 2
    assert (flagged & truth).sum() / truth.sum() > 0.8
    assert (flagged & ~truth).sum() / flagged.sum() < 0.1
    assert (table["ecl_lifetime"] >= table["ecl_12m"] - 1e-9).all()
    s1 = table["stage"] == 1
    assert table.loc[s1, "allowance"].equals(table.loc[s1, "ecl_12m"])
    s3 = table["stage"] == 3
    assert table.loc[s3, "allowance"].to_numpy() == pytest.approx(
        0.45 * table.loc[s3, "balance"].to_numpy()
    )


def test_stage_summary_totals(book):
    sample, ts_o, ts_r = book
    table = staging_table(ts_o, ts_r, sample.loans)
    summary = stage_summary(table).set_index("stage")
    assert summary.loc["total", "accounts"] == len(table)
    assert summary.loc["total", "allowance"] == pytest.approx(table["allowance"].sum())
    coverage = summary.loc[[1, 2, 3], "coverage"].to_numpy()
    assert (np.diff(coverage) > 0).all()


def test_threshold_sensitivity_is_monotone(book):
    sample, ts_o, ts_r = book
    sens = threshold_sensitivity(ts_o, ts_r, sample.loans, relative=(1.5, 2, 3, 5))
    assert sens["stage_2_share"].is_monotonic_decreasing
    assert sens["allowance"].is_monotonic_decreasing
    assert {"precision", "recall"} <= set(sens.columns)


def test_cli_ecl(tmp_path, capsys):
    out = tmp_path / "ecl.csv"
    code = main(["ecl", "--n", "800", "--n-history", "1500", "--output", str(out)])
    assert code == 0
    assert "coverage" in capsys.readouterr().out
    frame = pd.read_csv(out)
    assert set(frame["stage"]) <= {1, 2, 3}
