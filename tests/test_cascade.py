import json

import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.synthetic_applications import make_applications
from credit_risk.llm.cache import Budget
from credit_risk.llm.cascade import (
    accuracy_gap_interval,
    cascade_curve,
    cascade_records,
    cascade_study,
    choose_threshold,
    pareto_front,
    scale_budget,
    simulated_providers,
)


@pytest.fixture(scope="module")
def sample():
    return make_applications(120, seed=4)


@pytest.fixture(scope="module")
def records(sample):
    small, large = simulated_providers(0.1, 0.02, "verbal", seed=1)
    return cascade_records(sample.texts, sample.gold, small, large, "verbal", (3,))


def _toy():
    return pd.DataFrame(
        {
            "application": range(4),
            "gate": [0.2, 0.5, 0.9, 1.0],
            "s_stated": [2, 2, 2, 2],
            "s_correct": [0, 1, 2, 2],
            "s_unstated": [1, 1, 1, 1],
            "s_hallucinated": [1, 0, 0, 0],
            "s_calls": [1, 1, 1, 1],
            "s_cost": [0.1, 0.1, 0.1, 0.1],
            "l_stated": [2, 2, 2, 2],
            "l_correct": [2, 2, 2, 1],
            "l_unstated": [1, 1, 1, 1],
            "l_hallucinated": [0, 0, 0, 0],
            "l_calls": [1, 1, 1, 1],
            "l_cost": [1.0, 1.0, 1.0, 1.0],
        }
    )


def test_curve_on_known_records():
    curve = cascade_curve(_toy()).set_index("policy")
    assert curve.loc["small only", "accuracy"] == pytest.approx(5 / 8)
    assert curve.loc["small only", "hallucination"] == pytest.approx(0.25)
    row = curve.loc["tau=0.9"]
    assert row["escalation"] == 0.5 and row["accuracy"] == 1.0
    assert row["cost"] == pytest.approx(0.4 + 2.0) and row["calls"] == 6
    assert curve.loc["large only", "cost"] == pytest.approx(4.0)
    assert curve.loc["large only", "accuracy"] == pytest.approx(7 / 8)
    assert curve.loc["tau=0.9", "frontier"]
    assert not curve.loc["large only", "frontier"]


def test_duplicate_escalation_sets_are_dropped():
    toy = _toy()
    toy["gate"] = [0.5, 0.5, 1.0, 1.0]
    curve = cascade_curve(toy, thresholds=[0.0, 0.3, 0.5, 0.7, 1.0, 1.01])
    assert list(curve["policy"]) == ["small only", "tau=0.7", "tau=1.01", "large only"]


def test_pareto_front():
    mask = pareto_front([1, 2, 3, 2, 4], [0.5, 0.7, 0.9, 0.6, 0.9])
    assert mask.tolist() == [True, True, True, False, False]


def test_budget_marks_and_choice():
    toy = _toy()
    curve = cascade_curve(toy, Budget(max_cost=2.5, max_calls=6))
    within = dict(zip(curve["policy"], curve["within_budget"]))
    assert within["tau=0.9"] and not within["large only"]
    assert choose_threshold(toy, tolerance=0.0) == pytest.approx(0.5)
    assert choose_threshold(toy, tolerance=-0.1) == pytest.approx(0.9)
    tight = Budget(max_cost=1.0)
    assert choose_threshold(toy, tolerance=0.0, budget=tight) == 0.0
    assert choose_threshold(toy, budget=Budget(max_cost=0.1)) == 0.0


def test_large_only_is_chosen_when_cheapest():
    toy = _toy()
    toy["s_cost"] = 5.0
    assert np.isinf(choose_threshold(toy, tolerance=0.0))
    gap = accuracy_gap_interval(toy, np.inf, n_boot=50)
    assert gap == {"gap": 0.0, "lower": 0.0, "upper": 0.0}


def test_scale_budget():
    b = scale_budget(Budget(max_cost=2.0, max_calls=1000, max_latency_s=5.0), 500, 50)
    assert b.max_cost == pytest.approx(0.2) and b.max_calls == 100
    assert b.max_latency_s == 5.0


def test_records_bill_each_provider(records):
    assert (records["s_calls"] >= 1).all() and (records["l_calls"] >= 1).all()
    ratio = records["l_cost"].sum() / records["s_cost"].sum()
    assert 10 < ratio < 25
    assert records["gate"].between(0, 1).all()
    assert (records["s_correct"] <= records["s_stated"]).all()


def test_escalation_raises_accuracy(records):
    curve = cascade_curve(records)
    cascade = curve[curve["threshold"].notna()]
    assert cascade["escalation"].is_monotonic_increasing
    assert cascade["cost"].is_monotonic_increasing
    small = cascade.iloc[0]["accuracy"]
    large = curve.iloc[-1]["accuracy"]
    assert large > small
    assert curve["frontier"].iloc[0]


def test_gap_interval_covers_estimate(records):
    gap = accuracy_gap_interval(records, 0.9, n_boot=200)
    assert gap["lower"] <= gap["gap"] <= gap["upper"]
    assert gap["gap"] <= 0.0


def test_agreement_gate_needs_versions(sample):
    small, large = simulated_providers(gate="agreement")
    with pytest.raises(ValueError):
        cascade_records(sample.texts[:2], sample.gold[:2], small, large, "agreement")
    with pytest.raises(ValueError):
        cascade_records(sample.texts[:2], sample.gold[:2], small, large, "vote")


def test_agreement_study(sample):
    curve, summary = cascade_study(
        sample.texts, sample.gold, "agreement", budget=Budget(max_calls=1000), batch=500
    )
    assert {"small only", "large only"} <= set(curve["policy"])
    assert summary["applications"] == 60
    assert summary["test within budget"]
    assert summary["large only cost"] > 0


def test_cli(tmp_path, capsys):
    assert main(["cascade", "--n", "60", "--output-dir", str(tmp_path)]) == 0
    assert "large only" in capsys.readouterr().out
    summary = json.loads((tmp_path / "cascade.json").read_text())
    assert {"threshold", "cost saving", "accuracy gap lower"} <= set(summary)
    assert (tmp_path / "cascade.csv").exists()
