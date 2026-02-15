import json

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from credit_risk.cli import main
from credit_risk.llm.client import MockLLM
from credit_risk.llm.judge import (
    cohen_kappa,
    evaluate_agreement,
    judge_both_orders,
    judge_notice,
    kappa_interval,
    label_agreement,
    labeled_notices,
    load_pairs,
    position_bias,
    rule_judge_responder,
    self_preference,
)


@pytest.fixture(scope="module")
def rules():
    return MockLLM(rule_judge_responder(), model="rules")


def test_kappa_matches_scikit_learn():
    rng = np.random.default_rng(0)
    a = rng.choice(["x", "y", "z"], 200)
    b = np.where(rng.random(200) < 0.6, a, rng.choice(["x", "y", "z"], 200))
    assert cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))
    low, high = kappa_interval(a, b, n_boot=500)
    assert low < cohen_kappa(a, b) < high


def test_kappa_edge_cases():
    assert cohen_kappa(["a"] * 5, ["a"] * 5) == 1.0
    assert cohen_kappa(["a", "b"], ["b", "a"]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_rule_judge_agrees_with_reviewers_beyond_chance(rules):
    summary, detail = evaluate_agreement(rules)
    assert summary["n"] == len(labeled_notices())
    assert summary["unparsed"] == 0
    assert summary["false_alarm_rate"] == 0.0
    assert 0.5 < summary["kappa"] < 1.0
    assert summary["kappa_low"] < summary["kappa"] < summary["kappa_high"]
    missed = set(detail.loc[detail["label"] != detail["verdict"], "id"])
    assert "invented-reason-in-summary" in missed


def test_unparsed_judgment_counts_as_disagreement():
    broken = MockLLM(lambda s, u: "not json")
    summary, _ = evaluate_agreement(broken, labeled_notices()[:6])
    assert summary["unparsed"] == 6
    assert summary["accuracy"] == 0.0
    j = judge_notice(broken, [], {})
    assert not j.parsed and j.verdict is None


def test_rule_judge_has_no_position_bias(rules):
    results = judge_both_orders(rules)
    bias = position_bias(results)
    assert bias["consistency"] == 1.0
    assert bias["first_position_rate"] == 0.5
    assert label_agreement(results)["agreement"] >= 0.8


def first_position_judge(system, user):
    return json.dumps({"preferred": 1, "reason": "first"})


def test_position_bias_is_detected():
    results = judge_both_orders(MockLLM(first_position_judge))
    bias = position_bias(results)
    assert bias["consistency"] == 0.0
    assert bias["first_position_rate"] == 1.0
    assert bias["p_value"] < 0.001
    assert (results["score_first"] == 0.5).all()


def own_text_judge(own: set[str]):
    rules = rule_judge_responder()

    def respond(system, user):
        notices = [json.loads(x) for x in user.splitlines() if x.startswith("{")]
        if len(notices) == 2:
            mine = [json.dumps(n, sort_keys=True) in own for n in notices]
            if mine[0] != mine[1]:
                return json.dumps({"preferred": 1 if mine[0] else 2})
        return rules(system, user)

    return respond


def test_self_preference_is_detected():
    pairs = load_pairs()
    own = {
        json.dumps(p[side], sort_keys=True)
        for p in pairs
        for side, author in zip(("first", "second"), p["authors"])
        if author == "model-a" and p["label"] == "tie"
    }
    results = judge_both_orders(MockLLM(own_text_judge(own)), pairs)
    pref = self_preference(results, "model-a")
    assert pref["pairs"] == 6
    assert pref["own_win_rate"] == 1.0
    assert self_preference(results, "model-b")["own_win_rate"] == 0.0
    assert position_bias(results)["consistency"] == 1.0


def test_pairs_file_is_balanced():
    pairs = load_pairs()
    ties = [p for p in pairs if p["label"] == "tie"]
    assert sum(p["authors"][0] == "model-a" for p in ties) == len(ties) / 2
    for pair in pairs:
        assert [r["code"] for r in pair["first"]["reasons"]] or pair["first"]


def test_cli(capsys):
    assert main(["judge-eval", "--own-author", "model-a", "--show-misses"]) == 0
    out = capsys.readouterr().out
    assert "position bias" in out and "self-preference" in out
