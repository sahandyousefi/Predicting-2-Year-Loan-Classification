import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.competing import (
    ACTIVE,
    CAUSE,
    DEFAULT,
    PREPAID,
    CompetingSpec,
    simulate_competing,
)
from credit_risk.data.survival import DURATION
from credit_risk.features.engineering import FEATURE_COLUMNS, add_engineered_features
from credit_risk.models.competing_risks import (
    CompetingRisksHazard,
    aalen_johansen,
    competing_risks_study,
    lifetime_loss,
    subdistribution_hazard,
)
from credit_risk.models.survival import DiscreteTimeHazard, kaplan_meier
from credit_risk.portfolio.term_structure import term_structure


@pytest.fixture(scope="module")
def sample():
    return simulate_competing(CompetingSpec(n=8000, seed=3))


@pytest.fixture(scope="module")
def fitted(sample):
    f = sample.frame
    X = add_engineered_features(f)[FEATURE_COLUMNS]
    return CompetingRisksHazard().fit(X, f[DURATION], f[CAUSE]), X


def test_simulation_hits_both_targets(sample):
    def within_24(hazard):
        return 1 - np.prod(1 - hazard[:, :24], axis=1).mean()

    assert within_24(sample.default_hazard) == pytest.approx(0.15, abs=1e-6)
    assert within_24(sample.prepay_hazard) == pytest.approx(0.4, abs=1e-6)
    f = sample.frame
    assert (f.loc[f[CAUSE] == ACTIVE, DURATION] == 36).all()
    observed = (f[CAUSE] == DEFAULT).mean()
    assert observed == pytest.approx(sample.true_incidence()[:, -1].mean(), abs=0.015)


def test_prepayment_lowers_the_incidence_but_not_the_net_pd(sample):
    none = simulate_competing(CompetingSpec(n=8000, prepay_24=0.0, seed=3))
    assert not (none.frame[CAUSE] == PREPAID).any()
    assert none.true_incidence()[:, -1] == pytest.approx(none.true_net_pd())
    assert sample.true_net_pd() == pytest.approx(none.true_net_pd())
    assert (sample.true_incidence()[:, -1] < none.true_net_pd()).all()


def test_low_risk_loans_prepay_more_often_with_a_risk_link(sample):
    low = sample.default_hazard[:, 0] < np.median(sample.default_hazard[:, 0])
    assert sample.prepay_hazard[low].mean() > sample.prepay_hazard[~low].mean()


def test_aalen_johansen_matches_hand_computation():
    # Month 1: 5 at risk, 1 default and 1 prepaid. Month 2: 3 at risk, 1 default.
    duration, cause = [1, 1, 2, 3, 3], [DEFAULT, PREPAID, DEFAULT, PREPAID, ACTIVE]
    f_d = aalen_johansen(duration, cause, 4)
    f_p = aalen_johansen(duration, cause, 4, code=PREPAID)
    assert f_d == pytest.approx([0.2, 0.4, 0.4, 0.4])
    assert f_p == pytest.approx([0.2, 0.2, 0.4, 0.4])


def test_aalen_johansen_is_kaplan_meier_with_a_single_cause():
    duration, cause = np.array([1, 2, 2, 4, 5]), np.array([1, 0, 1, 1, 0])
    km = 1 - kaplan_meier(duration, cause, 5)
    assert aalen_johansen(duration, cause, 5) == pytest.approx(km)


def test_fitted_incidence_matches_the_truth_and_the_nonparametric_curve(sample, fitted):
    model, X = fitted
    incidence = model.incidence(X)
    truth = sample.true_incidence()
    f = sample.frame
    curve = aalen_johansen(f[DURATION], f[CAUSE], 36)
    for month in (12, 24, 36):
        assert incidence[:, month - 1].mean() == pytest.approx(
            curve[month - 1], abs=0.005
        )
    assert np.abs(incidence[:, -1] - truth[:, -1]).mean() < 0.02
    assert (np.diff(incidence, axis=1) >= 0).all()
    assert model.cumulative_pd(X, 36) == pytest.approx(incidence[:, -1])


def test_censoring_prepaid_loans_overstates_the_pd(sample, fitted):
    model, X = fitted
    f = sample.frame
    net = DiscreteTimeHazard().fit(X, f[DURATION], f[CAUSE] == DEFAULT)
    assert (net.cumulative_pd(X, 36) > model.cumulative_pd(X, 36)).all()
    assert net.cumulative_pd(X, 36).mean() == pytest.approx(
        sample.true_net_pd().mean(), abs=0.015
    )


def test_hazard_feeds_the_term_structure(fitted):
    model, X = fitted
    ts = term_structure(model, X.head(50))
    assert ts.cumulative == pytest.approx(model.incidence(X.head(50)))


def test_lifetime_loss_of_a_one_month_loan():
    # One month: default with probability 0.2, discounted by one month at 12%.
    loss = lifetime_loss(subdistribution_hazard(np.array([[0.2]])), lgd=0.5)
    assert loss == pytest.approx([0.2 * 0.5 / 1.01])


def test_invalid_inputs():
    with pytest.raises(ValueError, match="prepay_24"):
        simulate_competing(CompetingSpec(prepay_24=1.0))
    with pytest.raises(ValueError, match="max_months"):
        simulate_competing(CompetingSpec(max_months=12))
    X = np.zeros((2, 1))
    with pytest.raises(ValueError, match="unknown causes"):
        CompetingRisksHazard().fit(X, [1, 1], [1, 3])
    with pytest.raises(ValueError, match="no prepayment"):
        CompetingRisksHazard().fit(X, [1, 1], [1, 0])


def test_horizon_outside_the_window_is_refused(fitted):
    model, X = fitted
    with pytest.raises(ValueError, match="horizon"):
        model.cumulative_pd(X, 37)


def test_study_attributes_the_bias_to_prepayment():
    table = competing_risks_study(
        CompetingSpec(n=5000),
        settings=((0.0, 0.0, 0.0), (0.7, 0.5, 0.0)),
        repeats=2,
    ).set_index(["prepay_24", "estimate"])
    assert len(table) == 3
    net = table.loc[(0.7, "prepaid loans censored")]
    crude = table.loc[(0.7, "cumulative incidence")]
    assert table.loc[(0.0, "prepaid loans censored"), "ratio"] == (
        pytest.approx(1.0, abs=0.06)
    )
    assert crude["ratio"] == pytest.approx(1.0, abs=0.06)
    assert net["ratio"] > 1.3
    assert net["ratio_low_risk"] > net["ratio"]
    assert 1.1 < net["loss_ratio"] < net["ratio"]


def test_cli_runs_one_setting(tmp_path, capsys):
    argv = ["competing-risks", "--n", "2000", "--repeats", "1", "--prepay", "0.5"]
    assert main([*argv, "--output-dir", str(tmp_path)]) == 0
    table = pd.read_csv(tmp_path / "competing_risks.csv")
    assert table["prepay_24"].tolist() == [0.5, 0.5]
    assert "cumulative incidence" in capsys.readouterr().out
