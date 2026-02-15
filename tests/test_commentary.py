import json

import numpy as np
import pytest

from credit_risk.cli import main
from credit_risk.data.schema import FEATURES
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.llm.client import MockLLM
from credit_risk.llm.commentary import (
    check_commentary,
    draft_commentary,
    facts_from_tables,
    monitoring_tables,
    number_matches,
    numbers_in,
    performance_table,
    render_tables,
    template_commentary,
)
from credit_risk.llm.prompts import load_prompt
from credit_risk.monitoring.drift import drift_report


@pytest.fixture(scope="module")
def samples():
    ref = make_synthetic(SyntheticSpec(n=2000, seed=1))
    cur = make_synthetic(SyntheticSpec(n=2000, seed=2))
    cur["rev_util"] = cur["rev_util"] * 2.0 + 0.1
    return ref, cur


@pytest.fixture(scope="module")
def tables(samples):
    ref, cur = samples
    drift = drift_report(ref, cur, FEATURES)
    rng = np.random.default_rng(0)
    perf = performance_table(
        ref["dlq_2yrs"], rng.random(len(ref)), None, rng.random(len(cur))
    )
    return monitoring_tables(drift, perf)


def test_numbers_ignore_identifiers_and_keep_precision():
    found = numbers_in("late_30_59 has PSI 0.312, income 5,400 and 12.5% of 3 rows.")
    assert [(t, v, d, p) for t, v, d, p in found] == [
        ("0.312", 0.312, 3, False),
        ("5,400", 5400.0, 0, False),
        ("12.5%", 12.5, 1, True),
        ("3", 3.0, 0, False),
    ]


def test_number_matching_allows_only_the_rounding_written():
    assert number_matches(0.31, 2, False, [0.3149])
    assert not number_matches(0.31, 2, False, [0.3151])
    assert number_matches(12.5, 1, True, [0.1249])
    assert not number_matches(13.0, 0, True, [0.1249])
    assert not number_matches(0.31, 2, False, [])


def test_tables_alerts_and_facts(tables):
    tabs, alerts = tables
    assert alerts == ["rev_util"]
    facts = facts_from_tables(tabs)
    assert facts["summary.significant.count"] == 1
    assert "performance.roc_auc.current" not in facts
    assert "[drift.rev_util.psi]" in render_tables(tabs)


def test_template_commentary_verifies(tables):
    tabs, alerts = tables
    result = draft_commentary(tabs, alerts)
    assert result.valid and not result.fallback_used
    assert "rev_util" in result.text
    facts = facts_from_tables(tabs)
    assert (
        check_commentary({"sentences": template_commentary(tabs)}, facts, alerts) == []
    )


def drafted(sentences):
    return MockLLM(lambda s, u: json.dumps({"sentences": sentences}))


def test_correct_model_draft_is_published(tables):
    tabs, alerts = tables
    psi = facts_from_tables(tabs)["drift.rev_util.psi"]
    good = [
        {
            "text": f"rev_util shifted, with a PSI of {psi:.2f}.",
            "sources": ["drift.rev_util.psi"],
        }
    ]
    result = draft_commentary(tabs, alerts, drafted(good))
    assert result.valid and not result.fallback_used
    assert result.attempts == 1
    assert result.prompt_fingerprint == load_prompt("monitoring_commentary").fingerprint


@pytest.mark.parametrize(
    "sentence, problem",
    [
        (
            {"text": "rev_util has a PSI of 0.9.", "sources": ["drift.rev_util.psi"]},
            "0.9",
        ),
        ({"text": "rev_util moved by 7%.", "sources": []}, "7%"),
        ({"text": "rev_util shifted.", "sources": ["drift.nope.psi"]}, "unknown"),
    ],
)
def test_wrong_numbers_and_citations_fall_back(tables, sentence, problem):
    tabs, alerts = tables
    result = draft_commentary(tabs, alerts, drafted([sentence]))
    assert result.fallback_used and not result.valid
    assert result.attempts == 2
    assert any(problem in e for e in result.errors)
    assert (
        check_commentary(
            {"sentences": result.sentences}, facts_from_tables(tabs), alerts
        )
        == []
    )


def test_number_cited_from_another_cell_is_rejected(tables):
    tabs, _ = tables
    facts = facts_from_tables(tabs)
    mean = facts["drift.rev_util.current_mean"]
    draft = {
        "sentences": [
            {
                "text": f"The PSI of rev_util is {mean:.3f}.",
                "sources": ["drift.rev_util.psi"],
            }
        ]
    }
    assert check_commentary(draft, facts) != []


def test_missing_alert_is_rejected(tables):
    tabs, alerts = tables
    draft = {"sentences": [{"text": "Inputs are broadly stable.", "sources": []}]}
    errors = check_commentary(draft, facts_from_tables(tabs), alerts)
    assert errors == ["alert 'rev_util' is not discussed"]


def test_performance_table_handles_missing_outcomes():
    table = performance_table([0, 1, 0, 1], [0.1, 0.8, 0.3, 0.6], None, [0.2, 0.4])
    current = table.set_index("metric")["current"]
    assert current["mean_pd"] == pytest.approx(0.3)
    assert np.isnan(current["roc_auc"])
    assert table.set_index("metric").loc["roc_auc", "reference"] == 1.0


def test_cli(samples, tmp_path, capsys):
    ref, cur = samples
    ref.to_csv(tmp_path / "ref.csv", index=False)
    cur.drop(columns=["dlq_2yrs"]).to_csv(tmp_path / "cur.csv", index=False)
    assert (
        main(["commentary", str(tmp_path / "ref.csv"), str(tmp_path / "cur.csv")]) == 0
    )
    out = capsys.readouterr().out
    assert "rev_util has a PSI of" in out
    assert "alerts: rev_util" in out
