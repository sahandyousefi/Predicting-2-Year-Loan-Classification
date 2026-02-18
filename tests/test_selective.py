import json

import pandas as pd
import pytest

from credit_risk.data.synthetic_applications import make_applications
from credit_risk.llm.client import MockLLM
from credit_risk.llm.extraction_baseline import rule_based_responder
from credit_risk.llm.selective import (
    accuracy_lower_bound,
    choose_threshold,
    consensus,
    coverage_accuracy,
    evaluate_threshold,
    extract_with_agreement,
    noisy_rule_responder,
    selective_study,
    vote_table,
)


def test_consensus_majority_and_ties():
    vote = consensus([2, 2.0, 3])
    assert vote.value == 2 and vote.confidence == pytest.approx(2 / 3)
    assert consensus([None, None]).value is None
    assert consensus([None, None]).confidence == 0.0
    tie = consensus([5, 7, None, None])
    assert tie.value == 5 and tie.confidence == 0.25
    assert consensus(["car", "car", None]).confidence == pytest.approx(2 / 3)


def test_identical_runs_agree_fully():
    sample = make_applications(20, seed=1)
    client = MockLLM(rule_based_responder)
    for text in sample.texts:
        votes = extract_with_agreement(text, [(client, 1), (client, 2)])
        for vote in votes.values():
            assert vote.confidence in (0.0, 1.0)


def test_noisy_responder_is_deterministic_and_version_dependent():
    respond = noisy_rule_responder(0.5, seed=3)
    text = (
        "I earn $4,000 per month after tax. I have 3 open credit accounts. "
        "I have two dependents."
    )
    user = f'Application:\n"""\n{text}\n"""'
    assert respond("v1", user) == respond("v1", user)
    outputs = {respond(f"v{i}", user) for i in range(12)}
    assert len(outputs) > 1
    clean = json.loads(noisy_rule_responder(0.0)("v1", user))
    assert clean["fields"]["open_credit"]["value"] == 3


def _table():
    rows = [
        # stated, answered, confidence, correct
        (True, True, 1.0, True),
        (True, True, 1.0, True),
        (True, True, 0.5, False),
        (True, True, 0.5, True),
        (True, False, 0.0, False),
        (False, True, 0.5, False),
        (False, False, 0.0, False),
    ]
    return pd.DataFrame(
        [
            {
                "application": i,
                "field": "f",
                "stated": s,
                "answered": a,
                "confidence": c,
                "correct": k,
            }
            for i, (s, a, c, k) in enumerate(rows)
        ]
    )


def test_coverage_accuracy_by_hand():
    curve = coverage_accuracy(_table()).set_index("threshold")
    assert curve.loc[0.5, "coverage"] == pytest.approx(4 / 5)
    assert curve.loc[0.5, "accuracy"] == pytest.approx(3 / 4)
    assert curve.loc[0.5, "hallucination"] == pytest.approx(1 / 2)
    assert curve.loc[1.0, "coverage"] == pytest.approx(2 / 5)
    assert curve.loc[1.0, "accuracy"] == 1.0 and curve.loc[1.0, "errors"] == 0
    assert curve.loc[1.0, "hallucination"] == 0.0


def test_clopper_pearson_lower_bound():
    # With all n correct the bound is alpha ** (1 / n).
    assert accuracy_lower_bound(50, 50, 0.05) == pytest.approx(0.05 ** (1 / 50))
    assert accuracy_lower_bound(0, 10) == 0.0 and accuracy_lower_bound(0, 0) == 0.0
    assert accuracy_lower_bound(90, 100) < 0.9


def test_choose_threshold_needs_enough_evidence():
    table = _table()
    assert choose_threshold(table, target=0.7)[0] is None
    big = pd.concat([table] * 200, ignore_index=True)
    tau, coverage = choose_threshold(big, target=0.95)
    assert tau == 1.0 and coverage == pytest.approx(0.4)
    assert evaluate_threshold(big, None)["coverage"] == 0.0


def test_agreement_filters_independent_errors():
    sample = make_applications(160, seed=2)
    runs = [(MockLLM(noisy_rule_responder(0.15, seed=i)), 1 + i % 2) for i in range(3)]
    votes = [extract_with_agreement(t, runs) for t in sample.texts]
    curve = coverage_accuracy(vote_table(votes, sample.gold)).set_index("threshold")
    assert curve["coverage"].is_monotonic_decreasing
    assert curve.loc[1.0, "accuracy"] > curve.iloc[0]["accuracy"]
    assert (curve["hallucination"] == 0).all()


def test_selective_study_summary():
    sample = make_applications(120, seed=4)
    runs = [(MockLLM(noisy_rule_responder(0.1, seed=i)), 1 + i % 2) for i in range(3)]
    curve, summary = selective_study(runs, sample.texts, sample.gold, target=0.9)
    assert summary["runs"] == 3 and summary["threshold"] is not None
    assert 0 < summary["test coverage"] <= curve["coverage"].max()
    assert summary["test accuracy"] >= 0.9
