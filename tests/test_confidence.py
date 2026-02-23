import json

import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.synthetic_applications import make_applications
from credit_risk.llm.client import MockLLM
from credit_risk.llm.confidence import (
    calibration_error,
    compare_confidence,
    confidence_scores,
    confidence_study,
    reliability_table,
    verbalizing_responder,
)
from credit_risk.llm.extraction import extract_fields, stated_confidence
from credit_risk.llm.extraction_baseline import rule_based_responder
from credit_risk.llm.prompts import load_prompt


@pytest.fixture(scope="module")
def sample():
    return make_applications(160, seed=3)


def test_reliability_bins_and_ece():
    conf = np.array([0.05, 0.15, 0.95, 1.0, 1.0])
    ok = np.array([0, 0, 1, 1, 0])
    table = reliability_table(conf, ok)
    assert list(table["n"]) == [1, 1, 3]
    assert table["bin"].iloc[-1] == "[0.9, 1.0]"
    expected = (0.05 + 0.15 + 3 * abs(2 / 3 - (0.95 + 2) / 3)) / 5
    assert calibration_error(conf, ok) == pytest.approx(expected)
    assert calibration_error(np.full(4, 0.75), np.array([1, 1, 1, 0])) == 0


def test_scores_of_a_perfect_ranker():
    conf = np.array([0.2, 0.4, 0.6, 0.8])
    scores = confidence_scores(conf, np.array([0, 0, 1, 1]))
    assert scores["auroc"] == 1.0 and scores["accuracy"] == 0.5
    assert scores["brier"] == pytest.approx(np.mean([0.04, 0.16, 0.16, 0.04]))
    assert np.isnan(confidence_scores(conf, np.ones(4))["auroc"])


def test_stated_confidence_parsing():
    output = {
        "fields": {
            "age": {"value": 34, "evidence": "34", "confidence": 0.9},
            "monthly_inc": {"value": 4200, "evidence": "x", "confidence": 1.7},
            "dependents": {"value": 2, "evidence": "two", "confidence": True},
            "rev_util": {"value": None, "evidence": None, "confidence": 0.5},
        }
    }
    values = {"age": 34, "monthly_inc": 4200, "dependents": 2, "rev_util": None}
    assert stated_confidence(output, values) == {
        "age": 0.9,
        "monthly_inc": None,
        "dependents": None,
        "rev_util": None,
    }


def test_prompt_v3_returns_confidence_and_older_prompts_do_not(sample):
    assert load_prompt("application_extraction", 3).status == "candidate"
    assert load_prompt("application_extraction").version == 1
    text = sample.texts[0]
    verbal = extract_fields(text, MockLLM(verbalizing_responder(0.0)), version=3)
    answered = [k for k, v in verbal.values.items() if v is not None]
    assert answered and all(0 <= verbal.confidence[k] <= 1 for k in answered)
    plain = extract_fields(text, MockLLM(rule_based_responder))
    assert set(plain.confidence.values()) == {None}


def test_simulated_confidence_is_coarse_and_signals_corruption(sample):
    respond = verbalizing_responder(0.5, seed=1)
    system, _ = load_prompt("application_extraction", 3).render(fields="", text="")
    clean, corrupted = [], []
    for text in sample.texts[:80]:
        user = f'"""\n{text}\n"""'
        noisy = json.loads(respond(system, user))["fields"]
        ref = json.loads(verbalizing_responder(0.0)(system, user))["fields"]
        for name, item in noisy.items():
            if item["value"] is None:
                continue
            assert round(item["confidence"] * 20) == pytest.approx(
                item["confidence"] * 20
            )
            same = item["value"] == ref[name]["value"]
            (clean if same else corrupted).append(item["confidence"])
    assert len(clean) > 100 and len(corrupted) > 20
    assert np.mean(clean) > np.mean(corrupted)


def test_study_agreement_ranks_better_and_isotonic_fixes_level(sample):
    scores, curves = confidence_study(sample.texts, sample.gold, runs=5)
    s = scores.set_index("method")
    assert list(s.index) == [
        "verbal",
        "verbal_isotonic",
        "agreement",
        "agreement_isotonic",
    ]
    assert s.loc["agreement", "auroc"] > s.loc["verbal", "auroc"]
    assert s.loc["verbal_isotonic", "ece"] < s.loc["verbal", "ece"]
    assert s.loc["agreement_isotonic", "ece"] < s.loc["agreement", "ece"]
    assert set(curves) == set(s.index)
    assert all(isinstance(c, pd.DataFrame) and len(c) for c in curves.values())


def test_compare_skips_a_missing_method():
    table = pd.DataFrame(
        {
            "application": [0, 1, 2, 3],
            "method": "verbal",
            "confidence": [0.9, 0.8, 0.9, 0.6],
            "correct": [True, False, True, False],
        }
    )
    scores, curves = compare_confidence(table)
    assert list(scores["method"]) == ["verbal", "verbal_isotonic"]


def test_cli(tmp_path, capsys):
    args = ["confidence", "--n", "60", "--runs", "3", "--output-dir", str(tmp_path)]
    assert main(args) == 0
    assert (tmp_path / "confidence.csv").exists()
    assert "Reliability: agreement" in capsys.readouterr().out
