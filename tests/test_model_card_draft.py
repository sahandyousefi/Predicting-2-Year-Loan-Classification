import json

import pytest

from credit_risk.cli import main
from credit_risk.llm.client import BudgetExceeded, MockLLM
from credit_risk.llm.commentary import facts_from_tables
from credit_risk.llm.model_card import (
    SECTIONS,
    card_tables,
    check_sentence,
    draft_model_card,
    draft_section,
    evaluate_sentence_check,
    template_section,
)

METRICS = {
    "cv_roc_auc_mean": 0.7339,
    "cv_roc_auc_std": 0.0152,
    "test_default_threshold": {
        "threshold": 0.5,
        "accuracy": 0.6626,
        "precision": 0.6765,
        "recall": 0.6213,
        "f1": 0.6477,
        "roc_auc": 0.7219,
    },
    "test_tuned_threshold": {
        "threshold": 0.3426,
        "accuracy": 0.6165,
        "precision": 0.5791,
        "recall": 0.849,
        "f1": 0.6885,
        "roc_auc": 0.7219,
    },
    "test_intervals": {
        "roc_auc": {"estimate": 0.7219, "ci_low": 0.705, "ci_high": 0.7382},
        "ks": {"estimate": 0.3423, "ci_low": 0.3191, "ci_high": 0.3795},
        "brier": {"estimate": 0.2124, "ci_low": 0.2065, "ci_high": 0.2182},
        "ece": {"estimate": 0.0246, "ci_low": 0.0211, "ci_high": 0.0469},
    },
    "coefficients": {
        "late_severity": 0.9404,
        "rev_util": 0.7813,
        "age": -0.45,
        "open_credit": 0.0107,
    },
    "fingerprint": {"data_hash": "abc123", "config_hash": "def456"},
}


def _reply(sentences):
    return lambda system, user: json.dumps({"sentences": sentences})


def test_tables_cover_every_section():
    tables = card_tables(METRICS, top_k=3)
    assert set(tables) == set(SECTIONS)
    coefs = tables["drivers"]["coefficients"]
    assert list(coefs["feature"]) == ["late_severity", "rev_util", "age"]
    facts = facts_from_tables(tables["performance"])
    assert facts["test.roc_auc.coverage"] == 0.95
    assert facts["cv.roc_auc.mean"] == 0.7339


@pytest.mark.parametrize("name", list(SECTIONS))
def test_template_sections_verify(name):
    tables = card_tables(METRICS)[name]
    facts = facts_from_tables(tables)
    sentences = template_section(name, tables)
    assert sentences
    assert all(check_sentence(s, facts) is None for s in sentences)


def test_unverified_sentences_are_removed_and_rest_kept():
    tables = card_tables(METRICS)["performance"]
    client = MockLLM(
        _reply(
            [
                {
                    "text": "The test ROC-AUC is 0.722 (95% interval 0.705 to 0.738).",
                    "sources": [
                        "test.roc_auc.estimate",
                        "test.roc_auc.coverage",
                        "test.roc_auc.ci_low",
                        "test.roc_auc.ci_high",
                    ],
                },
                {"text": "The test KS is 0.36.", "sources": ["test.ks.estimate"]},
                {"text": "The model is robust.", "sources": []},
            ]
        )
    )
    section = draft_section("performance", tables, client)
    assert section.source == "model"
    assert len(section.sentences) == 1
    reasons = [r for _, r in section.removed]
    assert any("'0.36'" in r for r in reasons)
    assert "cites no cell" in reasons


def test_wrong_direction_is_removed():
    tables = card_tables(METRICS)["drivers"]
    client = MockLLM(
        _reply(
            [
                {
                    "text": "Higher utilization raises the probability of default.",
                    "sources": ["coefficients.rev_util.coefficient"],
                },
                {
                    "text": "Older applicants are more likely to default.",
                    "sources": ["coefficients.age.coefficient"],
                },
            ]
        )
    )
    section = draft_section("drivers", tables, client)
    assert [s["text"] for s in section.sentences] == [
        "Higher utilization raises the probability of default."
    ]
    assert "contradicts coefficients.age.coefficient" in section.removed[0][1]


def test_section_falls_back_when_nothing_verifies():
    tables = card_tables(METRICS)["decision"]
    client = MockLLM(_reply([{"text": "Recall is 0.9.", "sources": []}]))
    section = draft_section("decision", tables, client, max_attempts=2)
    assert section.source == "template"
    assert section.attempts == 2 and len(client.calls) == 2
    assert len(section.removed) == 2


def test_invalid_json_and_budget_fall_back():
    tables = card_tables(METRICS)["decision"]
    section = draft_section("decision", tables, MockLLM(lambda s, u: "not json"))
    assert section.source == "template"
    assert section.removed[0][1].startswith("invalid JSON")

    def broke(system, user):
        raise BudgetExceeded("cap")

    section = draft_section("decision", tables, MockLLM(broke))
    assert section.source == "template" and "budget" in section.removed[0][1]


def test_prompt_shows_cell_identifiers():
    tables = card_tables(METRICS)["drivers"]
    client = MockLLM(_reply([]))
    draft_section("drivers", tables, client, max_attempts=1)
    system, user = client.calls[0]
    assert "[coefficients.age.coefficient]" in user
    assert "Main drivers" in user and "JSON" in system


def test_card_markdown_records_provenance():
    card = draft_model_card(METRICS)
    text = card.to_markdown()
    for title, _ in SECTIONS.values():
        assert f"## {title}" in text
    assert "| Performance | template |" in text
    assert "data_hash abc123" in text
    assert card.prompt_fingerprint in text


def test_sentence_check_evaluation_set():
    table = evaluate_sentence_check().set_index("category")
    for category in ("supported", "wrong_number", "uncited", "wrong_direction"):
        assert table.loc[category, "correct"] == table.loc[category, "cases"]
    assert table.loc["known_miss", "correct"] == 0


def test_cli_draft_card(tmp_path, capsys):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(METRICS))
    out = tmp_path / "card.md"
    assert main(["draft-card", str(path), "--output", str(out)]) == 0
    assert "## Main drivers" in out.read_text()
    assert main(["draft-card", "--eval"]) == 0
    assert "known_miss" in capsys.readouterr().out
    assert main(["draft-card"]) == 2
