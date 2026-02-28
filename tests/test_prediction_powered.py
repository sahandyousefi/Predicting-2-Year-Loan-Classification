import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.llm.prediction_powered import (
    METHODS,
    JudgeProfile,
    coverage_study,
    estimate_from_reviews,
    offline_judge_profile,
    prediction_powered_mean,
    reviews_needed,
    sample_mean,
    tuned_weight,
)


def _scores(judge, n=300, total=4000, pass_rate=0.8, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=total) < pass_rate).astype(float)
    f = judge.score(y, rng)
    return y[:n], f[:n], f[n:]


GOOD = JudgeProfile("good", 0.9, 0.03)


def test_zero_weight_is_the_reviewed_mean():
    y, f, rest = _scores(GOOD)
    got, alone = prediction_powered_mean(y, f, rest, weight=0.0), sample_mean(y)
    assert got.estimate == pytest.approx(alone.estimate)
    assert got.std_error == pytest.approx(alone.std_error)


def test_full_weight_matches_the_definition():
    y, f, rest = _scores(GOOD)
    got = prediction_powered_mean(y, f, rest, weight=1.0)
    assert got.estimate == pytest.approx(rest.mean() + (y - f).mean())
    variance = (y - f).var(ddof=1) / len(y) + rest.var(ddof=1) / len(rest)
    assert got.std_error == pytest.approx(np.sqrt(variance))


def test_tuned_weight_is_near_the_variance_minimum():
    y, f, rest = _scores(GOOD, n=2000, total=20_000)
    grid = np.linspace(0, 1, 201)
    errors = [prediction_powered_mean(y, f, rest, w).std_error for w in grid]
    assert tuned_weight(y, f, rest) == pytest.approx(grid[np.argmin(errors)], abs=0.03)


def test_judge_without_variation_is_ignored():
    y = np.array([0.0, 1.0, 1.0, 0.0])
    estimate = prediction_powered_mean(y, np.ones(4), np.ones(50))
    assert estimate.weight == 0
    assert estimate.estimate == pytest.approx(0.5)


def test_constant_judge_bias_is_removed():
    rng = np.random.default_rng(0)
    quality = rng.normal(3, 1, 3000)
    judge = quality + 0.7 + rng.normal(0, 0.2, 3000)
    got = prediction_powered_mean(quality[:200], judge[:200], judge[200:])
    assert judge.mean() > quality.mean() + 0.6
    assert got.lower < quality.mean() < got.upper
    assert got.std_error < 0.5 * sample_mean(quality[:200]).std_error


def test_adjustment_adds_half_an_observation_per_cell():
    y, f = np.ones(10), np.ones(10)
    rest = np.array([0.0] * 5 + [1.0] * 95)
    plain = prediction_powered_mean(y, f, rest, weight=1.0)
    adjusted = prediction_powered_mean(y, f, rest, weight=1.0, adjust=True)
    assert adjusted.estimate == pytest.approx(plain.estimate)
    assert adjusted.std_error > 2 * plain.std_error
    with pytest.raises(ValueError, match="0 and 1"):
        prediction_powered_mean(y * 0.5, f, rest, adjust=True)


def test_invalid_samples_are_rejected():
    with pytest.raises(ValueError, match="paired"):
        prediction_powered_mean([1, 0], [1, 0, 1], [1, 0])
    with pytest.raises(ValueError, match="at least two"):
        prediction_powered_mean([1], [1], [1, 0])
    with pytest.raises(ValueError, match="error rates"):
        JudgeProfile("x", 1.2, 0)


def test_reviews_needed_agree_with_the_interval():
    alone, with_judge = reviews_needed(0.8, GOOD, 0.03, 20_000)
    assert alone == pytest.approx(1.96**2 * 0.16 / 0.03**2, rel=1e-3)
    n = round(with_judge)
    variances = []
    for seed in range(200):
        y, f, rest = _scores(GOOD, n=n, total=n + 2000, seed=seed)
        variances.append(prediction_powered_mean(y, f, rest).std_error ** 2)
    _, smaller_pool = reviews_needed(0.8, GOOD, 0.03, 2000)
    assert smaller_pool > with_judge
    expected = (0.03 / 1.96) ** 2
    assert np.mean(variances) == pytest.approx(expected, rel=0.25)
    useless = reviews_needed(0.8, JudgeProfile("coin", 0.3, 0.3), 0.03, 20_000)
    assert useless[1] == pytest.approx(useless[0])


def test_study_separates_bias_from_width():
    judges = [JudgeProfile("lenient", 0.5, 0.01)]
    table = coverage_study(judges, 0.85, 200, 3000, repeats=300).set_index("method")
    assert list(table.index) == list(METHODS)
    assert table.loc["judge only", "coverage"] < 0.1
    assert table.loc["ppi tuned, adjusted", "coverage"] > 0.9
    assert table.loc["ppi tuned", "width"] < table.loc["reviewed only", "width"]
    assert table.loc["ppi tuned", "reviews_equivalent"] > 200


def test_offline_judge_profile_comes_from_the_labeled_drafts():
    judge = offline_judge_profile()
    assert judge.recall == pytest.approx(20 / 23)
    assert judge.false_alarm == 0


def test_estimates_from_a_review_table(tmp_path, capsys):
    y, f, rest = _scores(GOOD)
    reviews = pd.DataFrame(
        {
            "judge": np.concatenate([f, rest]),
            "reviewer": np.concatenate([y, np.full(len(rest), np.nan)]),
        }
    )
    table = estimate_from_reviews(reviews).set_index("method")
    expected = prediction_powered_mean(y, f, rest)
    assert table.loc["ppi tuned", "estimate"] == pytest.approx(expected.estimate)
    assert "ppi tuned, adjusted" in table.index
    graded = estimate_from_reviews(reviews * 4)
    assert "ppi tuned, adjusted" not in set(graded["method"])
    with pytest.raises(ValueError, match="missing columns"):
        estimate_from_reviews(reviews[["judge"]])

    path = tmp_path / "reviews.csv"
    reviews.to_csv(path, index=False)
    assert main(["judge-ppi", "--reviews", str(path)]) == 0
    assert "ppi tuned" in capsys.readouterr().out
