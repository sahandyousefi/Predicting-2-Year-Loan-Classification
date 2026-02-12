import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.explain.counterfactual import (
    DEFAULT_ACTIONS,
    Action,
    bundle_predictor,
    find_counterfactual,
    recourse_summary,
)
from credit_risk.features.engineering import FEATURE_COLUMNS, build_xy
from credit_risk.models.train import build_pipeline

IMMUTABLE = [a.name for a in DEFAULT_ACTIONS if a.direction == 0]


def _linear(raw: pd.DataFrame) -> np.ndarray:
    z = -3 + 3 * raw["rev_util"] + 1.0 * raw["late_90"] - 0.0002 * raw["monthly_inc"]
    return expit(z.to_numpy())


def _applicant(**kw):
    base = dict(
        age=35,
        monthly_inc=3000,
        debt_ratio=0.5,
        rev_util=0.9,
        open_credit=8,
        real_estate=0,
        dependents=1,
        late_30_59=0,
        late_60_89=0,
        late_90=1,
    )
    return {**base, **kw}


@pytest.fixture(scope="module")
def fitted():
    df = make_synthetic(SyntheticSpec(n=4000, seed=0))
    X, y = build_xy(df)
    model = build_pipeline(random_state=0).fit(X, y)
    return df.drop(columns="dlq_2yrs"), bundle_predictor(model, FEATURE_COLUMNS)


def test_linear_counterfactual_respects_directions_and_is_minimal():
    x = _applicant()
    cf = find_counterfactual(_linear, x, threshold=0.2)
    assert cf.pd_before >= 0.2 and cf.found
    assert cf.proposal["rev_util"] <= x["rev_util"]
    assert cf.proposal["monthly_inc"] >= x["monthly_inc"]
    for name in IMMUTABLE:
        assert cf.proposal[name] == x[name]
    # No single change can be reverted without crossing the cut-off.
    for name, (old, _) in cf.changes.items():
        trial = pd.DataFrame([{**cf.proposal, name: old}])
        assert _linear(trial)[0] >= 0.2


def test_no_recourse_when_risk_is_immutable():
    x = _applicant(late_90=8)
    cf = find_counterfactual(_linear, x, threshold=0.2)
    assert not cf.found
    assert cf.proposal["late_90"] == 8


def test_approved_applicant_needs_no_change():
    x = _applicant(rev_util=0.1, late_90=0)
    cf = find_counterfactual(_linear, x, threshold=0.2)
    assert cf.found and cf.changes == {} and cf.cost == 0.0


def test_action_validation_and_bounds():
    with pytest.raises(ValueError):
        Action("rev_util", 2)
    with pytest.raises(ValueError):
        Action("rev_util", -1, step=0.0, limit=1.0)
    inc = Action("monthly_inc", 1, step=0.1, limit=0.2, relative=True, scale=1.0)
    assert inc.bounds(1000) == (1000, 1200)
    value = 1000.0
    for _ in range(5):
        value = inc.move(value, 1000)
    assert value == pytest.approx(1200)


def test_recourse_on_fitted_pipeline(fitted):
    raw, predict = fitted
    sample = raw.iloc[:300]
    threshold = float(np.quantile(predict(sample), 0.8))
    table = recourse_summary(predict, sample, threshold)
    assert len(table) == int((predict(sample) >= threshold).sum())
    assert table["found"].mean() > 0.3
    found = table[table["found"]]
    assert (found["pd_after"] < threshold).all()
    orig = sample.loc[found["index"]]
    assert (found["new_rev_util"].to_numpy() <= orig["rev_util"].to_numpy()).all()
    inc = found["new_monthly_inc"].to_numpy()
    assert (inc >= orig["monthly_inc"].to_numpy()).all()
