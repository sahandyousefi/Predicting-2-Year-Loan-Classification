import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.evaluation.segmentation import (
    APPROACHES,
    ESTABLISHED,
    THIN,
    make_segmented_synthetic,
    segment_predictions,
    segment_report,
    segment_sizes,
    segmentation_analysis,
    thin_file_segment,
)
from credit_risk.features.engineering import TARGET, build_xy


@pytest.fixture(scope="module")
def heterogeneous():
    return make_segmented_synthetic(n=6000, heterogeneity=1.5, seed=1)


def test_thin_file_segment_threshold():
    df = pd.DataFrame({"open_credit": [0, 5, 6, 12]})
    assert list(thin_file_segment(df, 5)) == [THIN, THIN, ESTABLISHED, ESTABLISHED]
    with pytest.raises(ValueError):
        thin_file_segment(pd.DataFrame({"age": [30]}))


def test_segmented_synthetic_hits_base_rate_and_is_reproducible():
    a = make_segmented_synthetic(n=3000, heterogeneity=1.0, base_rate=0.15, seed=4)
    b = make_segmented_synthetic(n=3000, heterogeneity=1.0, base_rate=0.15, seed=4)
    pd.testing.assert_frame_equal(a, b)
    assert a[TARGET].mean() == pytest.approx(0.15, abs=0.02)


def test_report_has_every_segment_and_design(heterogeneous):
    result = segmentation_analysis(heterogeneous, seed=0)
    report = result.report
    assert set(report["segment"]) == {THIN, ESTABLISHED, "all"}
    assert set(report["approach"]) == set(APPROACHES)
    pooled = report[report["approach"] == "pooled"]
    assert (pooled["auc_diff"] == 0).all() and pooled["p_value"].isna().all()
    sizes = report.groupby("segment")["n"].first()
    assert sizes[THIN] + sizes[ESTABLISHED] == sizes["all"]
    assert 0.1 < result.thin_share < 0.3


def test_heterogeneity_is_detected_in_thin_segment(heterogeneous):
    report = segmentation_analysis(heterogeneous, seed=0).report.set_index(
        ["segment", "approach"]
    )
    for design in ("interaction", "separate"):
        row = report.loc[(THIN, design)]
        assert row["auc_diff"] > 0 and row["p_value"] < 0.05
        assert (
            abs(row["obs_exp"] - 1)
            <= abs(report.loc[(THIN, "pooled"), "obs_exp"] - 1) + 0.05
        )


def test_no_gain_without_heterogeneity():
    df = make_segmented_synthetic(n=6000, heterogeneity=0.0, seed=2)
    report = segmentation_analysis(df, seed=0).report
    others = report[report["approach"] != "pooled"]
    assert (others["p_value"] > 0.01).all()


def test_separate_matches_segment_fit(heterogeneous):
    X, y = build_xy(heterogeneous)
    seg = thin_file_segment(heterogeneous)
    preds = segment_predictions(X, y.to_numpy(), seg, X, seg)
    assert set(preds) == set(APPROACHES)
    for p in preds.values():
        assert p.shape == (len(X),) and np.all((p > 0) & (p < 1))


def test_segment_needs_both_outcomes():
    X = pd.DataFrame({"a": np.arange(8.0)})
    y = np.array([0, 0, 0, 0, 0, 1, 0, 1])
    seg = np.array([THIN] * 4 + [ESTABLISHED] * 4)
    with pytest.raises(ValueError, match="both outcomes"):
        segment_predictions(X, y, seg, X, seg)
    with pytest.raises(ValueError, match="single outcome"):
        segment_report(y, seg, {"pooled": np.full(8, 0.3)})


def test_sizes_count_events_per_parameter():
    y = np.array([1, 0, 0, 0, 1, 1, 0, 0, 0, 0])
    seg = np.array([THIN] * 4 + [ESTABLISHED] * 6)
    sizes = segment_sizes(y, seg, n_features=3).set_index("model")
    assert sizes.loc["pooled", "parameters"] == 4
    assert sizes.loc["interaction", "parameters"] == 8
    assert sizes.loc[f"separate:{THIN}", "events_per_parameter"] == pytest.approx(0.25)
    assert sizes.loc[f"separate:{ESTABLISHED}", "defaults"] == 2


def test_cli_segmentation(tmp_path, capsys):
    code = main(
        [
            "segmentation",
            "--n",
            "3000",
            "--heterogeneity",
            "0",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert (tmp_path / "segmentation_heterogeneity_0.csv").exists()
    assert "thin-file share" in capsys.readouterr().out
