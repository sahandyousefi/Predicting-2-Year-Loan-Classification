import base64

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from credit_risk.config import CostConfig
from credit_risk.reporting import figures


@pytest.fixture(scope="module")
def scored():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.3, 800)
    good = 1 / (1 + np.exp(-(1.5 * y - 1 + rng.normal(0, 1, 800))))
    weak = 1 / (1 + np.exp(-(0.4 * y - 1 + rng.normal(0, 1, 800))))
    return y, {"strong": good, "weak": weak}


def _lines(fig):
    return [line for ax in fig.axes for line in ax.get_lines()]


def test_roc_legend_reports_auc(scored):
    y, scores = scored
    fig = figures.roc_figure(y, scores)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert labels[0].startswith("strong (AUC 0.")
    assert len(labels) == 2


def test_reliability_points_match_table(scored):
    from credit_risk.evaluation.calibration import reliability_table

    y, scores = scored
    fig = figures.reliability_figure(y, {"strong": scores["strong"]}, n_bins=8)
    line = fig.axes[0].get_lines()[0]
    table = reliability_table(y, scores["strong"], 8)
    np.testing.assert_allclose(line.get_xdata(), table["mean_pred"])
    np.testing.assert_allclose(line.get_ydata(), table["observed"])


def test_gain_curves_end_at_one(scored):
    y, scores = scored
    fig = figures.gain_figure(y, scores)
    for line in fig.axes[0].get_lines()[:2]:
        assert line.get_xdata()[0] == 0 and line.get_ydata()[-1] == pytest.approx(1)
        assert np.all(np.diff(line.get_ydata()) >= 0)


def test_score_distribution_title_has_ks(scored):
    y, scores = scored
    fig = figures.score_distribution_figure(y, scores["strong"])
    assert fig.axes[0].get_title().startswith("Score separation, KS 0.")


def test_profit_figure_marks_breakeven(scored):
    y, scores = scored
    cost = CostConfig(lgd=0.45, ead=1.0, margin=0.08)
    fig = figures.profit_figure(y, scores["strong"], cost)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert any(label.endswith(f"{0.08 / 0.53:.3f}") for label in labels)
    assert len(fig.axes) == 2


def test_ice_figure_draws_pdp_last():
    grid = np.linspace(0, 1, 5)
    ice = pd.DataFrame(np.tile(grid, (10, 1)) * np.arange(1, 11)[:, None], columns=grid)
    fig = figures.ice_figure(ice, "rev_util", n_lines=4)
    lines = _lines(fig)
    assert len(lines) == 5
    np.testing.assert_allclose(lines[-1].get_ydata(), ice.mean(axis=0))


def test_vintage_figure_shades_out_of_time():
    table = pd.DataFrame(
        {
            "vintage": [f"2020-{m:02d}" for m in range(1, 7)],
            "default_rate": 0.2,
            "mean_pd": 0.21,
            "roc_auc": 0.75,
            "period": ["in_time"] * 4 + ["out_of_time"] * 2,
        }
    )
    fig = figures.vintage_figure(table)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert "out of time" in labels and "AUC" in labels


def test_save_and_encode(tmp_path, scored):
    y, scores = scored
    fig = figures.roc_figure(y, scores)
    path = figures.save_figure(fig, tmp_path / "sub" / "roc.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert base64.b64decode(figures.figure_to_base64(fig))[:4] == b"\x89PNG"
