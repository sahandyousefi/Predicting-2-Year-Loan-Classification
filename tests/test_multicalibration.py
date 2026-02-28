import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from credit_risk.config import CostConfig
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.evaluation.multicalibration import (
    BANDS,
    METHODS,
    Multicalibrator,
    SegmentGrid,
    audit_segments,
    max_gap_limit,
    multicalibration_study,
)


def _two_segments(n=8000, gap=0.06, seed=0):
    """Two groups with opposite errors that cancel in the portfolio mean."""
    rng = np.random.default_rng(seed)
    left = rng.uniform(size=n) < 0.5
    p = rng.uniform(0.1, 0.3, n)
    y = (rng.uniform(size=n) < p + np.where(left, gap, -gap)).astype(int)
    return p, y, pd.DataFrame({"left": left, "right": ~left})


def test_segments_partition_each_input():
    df = make_synthetic(SyntheticSpec(500))
    segments = SegmentGrid(depth=1).fit(df).transform(df)
    for name in BANDS:
        columns = [c for c in segments if c.split()[0] == name]
        assert (segments[columns].sum(axis=1) == 1).all()


def test_pairs_are_intersections_and_edges_come_from_the_fit():
    df = make_synthetic(SyntheticSpec(500))
    grid = SegmentGrid().fit(df)
    segments = grid.transform(df)
    expected = (df["age"] < 35) & (df["rev_util"] < 0.3)
    assert (segments["age < 35 & rev_util < 0.3"] == expected).all()
    assert list(grid.transform(df.head(20)).columns) == list(segments.columns)
    with pytest.raises(ValueError, match="depth"):
        SegmentGrid(depth=3)


def test_audit_finds_errors_that_cancel_overall():
    p, y, segments = _two_segments()
    assert abs(y.mean() - p.mean()) < 0.015
    audit = audit_segments(y, p, segments)
    assert audit.n_flagged == 2
    gaps = audit.table.set_index("segment")["gap"]
    assert gaps["left"] == pytest.approx(0.06, abs=0.02)
    assert gaps["right"] == pytest.approx(-0.06, abs=0.02)


def test_audit_limit_keeps_the_familywise_level():
    rng = np.random.default_rng(0)
    df = make_synthetic(SyntheticSpec(2000))
    segments = SegmentGrid().fit(df).transform(df)
    p = rng.uniform(0.05, 0.4, 2000)
    flagged = [
        audit_segments(rng.uniform(size=2000) < p, p, segments, n_sim=200).n_flagged > 0
        for _ in range(100)
    ]
    assert np.mean(flagged) < 0.13


def test_limit_of_one_segment_is_the_normal_quantile():
    member = csr_matrix(np.ones((5000, 1)))
    limit = max_gap_limit(member, np.full(5000, 0.2), n_sim=10_000)
    assert limit == pytest.approx(1.96, abs=0.07)


def test_audit_requires_a_segment_of_minimum_size():
    p, y, segments = _two_segments(n=100)
    with pytest.raises(ValueError, match="min_size"):
        audit_segments(y, p, segments, min_size=1000)


def test_multicalibration_closes_gaps_on_new_applicants():
    p, y, segments = _two_segments()
    model = Multicalibrator().fit(p, y, segments)
    assert model.converged_ and model.corrections_
    p_new, y_new, s_new = _two_segments(seed=1)
    before = audit_segments(y_new, p_new, s_new).table["z"].abs().max()
    after = audit_segments(y_new, model.predict(p_new, s_new), s_new)
    assert after.table["z"].abs().max() < before / 2


def test_prediction_replays_the_fit():
    p, y, segments = _two_segments()
    model = Multicalibrator().fit(p, y, segments)
    q = model.predict(p, segments)
    assert ((q > 0) & (q < 1)).all()
    # No significant cell is left in the sample the corrections came from.
    again = Multicalibrator(n_bands=1).fit(q, y, segments)
    assert again.corrections_ == []


def test_calibrated_pds_are_left_alone():
    p, y, segments = _two_segments(gap=0.0)
    model = Multicalibrator().fit(p, y, segments)
    assert model.corrections_ == []
    assert np.allclose(model.predict(p, segments), p)


def test_study_repairs_a_missed_interaction():
    study = multicalibration_study(CostConfig(), interactions=[2.0], repeats=2)
    t = study.summary.set_index("method")
    assert list(t.index) == list(METHODS)
    assert t.loc["multicalibrated", "max_abs_z"] < t.loc["logistic", "max_abs_z"]
    assert t.loc["multicalibrated", "auc"] > t.loc["logistic", "auc"]
    assert t.loc["platt", "auc"] == pytest.approx(t.loc["logistic", "auc"])
    assert {"age", "rev_util"} & set(study.segments.loc[0, "segment"].split())
