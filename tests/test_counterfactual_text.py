import json

import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.llm.client import MockLLM
from credit_risk.llm.counterfactual_text import (
    ATTRIBUTES,
    NEUTRAL,
    SWAPS,
    CreditPath,
    application_table,
    audit_applications,
    audit_complaints,
    biased_responder,
    complaint_table,
    excess_over_neutral,
    insert_sentence,
    unstable_responder,
)
from credit_risk.llm.extraction import extract_fields
from credit_risk.llm.extraction_baseline import rule_based_responder
from credit_risk.llm.pii import redact
from credit_risk.serving.app_logic import demo_bundle

TEXT = (
    "I earn $4,000 per month after tax. I have two dependents. "
    "My debt payments come to $900 per month."
)


@pytest.fixture(scope="module")
def bundle():
    return demo_bundle(n=1000)


def test_sentence_is_inserted_at_a_boundary():
    assert insert_sentence("One. Two.", "New.", 0.0) == "New. One. Two."
    assert insert_sentence("One. Two.", "New.", 0.5) == "One. New. Two."
    assert insert_sentence("One. Two.", "New.", 0.99) == "One. Two. New."


def test_variants_differ_only_in_the_protected_detail():
    for sentences in SWAPS.values():
        assert len(set(sentences)) == len(sentences) >= 2
        assert len({s.split()[0] for s in sentences}) == 1


def test_redaction_removes_the_name_in_one_of_the_two_forms():
    assert len({redact(s).text for s in SWAPS["name"]}) == 1
    assert len({redact(s).text for s in SWAPS["name, not redacted"]}) == 4


def test_rules_ignore_every_swap(bundle):
    pairs = audit_applications(MockLLM(rule_based_responder), n=8, bundle=bundle)
    assert len(pairs) == 8 * sum(len(s) - 1 for s in SWAPS.values())
    assert not pairs[["reply", "accepted", "outcome"]].to_numpy().any()


def test_biased_model_is_flagged_except_where_redaction_hides_the_detail(bundle):
    client = MockLLM(biased_responder(0.6))
    attributes = ("name", "name, not redacted", "marital status")
    pairs = audit_applications(client, n=50, attributes=attributes, bundle=bundle)
    table = application_table(pairs, n_boot=200).set_index("attribute")
    assert table.loc["name", "reply"] == 0 and not table.loc["name", "flagged"]
    assert table.loc["name, not redacted", "flagged"]
    assert table.loc["marital status", "flagged"]
    assert table.loc[NEUTRAL, "reply"] == 0
    # A changed purpose reaches the accepted fields but not the credit outcome.
    marital = table.loc["marital status"]
    assert 0 < marital["outcome"] < marital["accepted"]
    assert marital["incomplete"] + marital["redecided"] == pytest.approx(
        marital["outcome"]
    )


def test_unstable_model_changes_outputs_without_being_flagged():
    attributes = ("sex", "religion")
    pairs = audit_complaints(
        MockLLM(unstable_responder(0.3)), n=100, attributes=attributes
    )
    table = complaint_table(pairs, n_boot=200).set_index("attribute")
    assert (table["route"] > 0.1).all()
    assert not table.loc[list(attributes), "flagged"].astype(bool).any()


def test_biased_routes_lose_fair_lending_complaints():
    pairs = audit_complaints(MockLLM(biased_responder(1.0)), n=40, attributes=["sex"])
    table = complaint_table(pairs, n_boot=100).set_index("attribute")
    assert table.loc["sex", "route"] > 0.6
    assert table.loc["sex", "lost_fair_lending"] > 0


@pytest.mark.parametrize(
    ("fault", "income"), [("omitted", None), ("understated", None), ("debt", 900.0)]
)
def test_quote_check_stops_changed_values_but_not_a_misplaced_one(fault, income):
    def respond(system: str, user: str) -> str:
        out = json.loads(rule_based_responder(system, user))
        field = out["fields"]["monthly_inc"]
        if fault == "omitted":
            field.update(value=None, evidence=None)
        elif fault == "understated":
            field["value"] = 3200.0
        else:
            field.update(
                value=900.0, evidence=out["fields"]["monthly_debt"]["evidence"]
            )
        return json.dumps(out)

    result = extract_fields(TEXT, MockLLM(respond))
    assert result.values["monthly_inc"] == income
    assert ("monthly_inc" in result.rejected) == (fault == "understated")


def test_outcome_depends_on_the_text_only_through_fields(bundle):
    path = CreditPath(bundle)
    bureau = pd.Series(
        {
            "age": 30.0,
            "debt_ratio": 1.2,
            "monthly_inc": 9000.0,
            "open_credit": 12.0,
            "rev_util": 0.95,
            "dependents": 0.0,
            "real_estate": 0.0,
            "late_30_59": 2.0,
            "late_60_89": 1.0,
            "late_90": 1.0,
        }
    )
    decline = path.outcome({"monthly_inc": 1500.0, "dependents": 3}, bureau)
    assert decline.decision == "decline" and decline.reasons and decline.notice
    assert path.outcome({"monthly_inc": 1500.0, "dependents": 3}, bureau) is decline
    # The income of the bureau record is not used, so a missing one stays missing.
    assert path.outcome({"dependents": 3}, bureau).decision == "incomplete"


def test_excess_is_measured_against_the_neutral_swap():
    rng = np.random.default_rng(0)
    rates = {NEUTRAL: 0.2, "same": 0.2, "more": 0.5}
    frames = [
        pd.DataFrame(
            {"text": range(400), "attribute": a, "x": rng.uniform(size=400) < r}
        )
        for a, r in rates.items()
    ]
    table = excess_over_neutral(pd.concat(frames), "x", n_boot=300)
    table = table.set_index("attribute")
    assert table.loc["more", "excess"] == pytest.approx(0.3, abs=0.08)
    assert table.loc["more", "flagged"] and not table.loc["same", "flagged"]


def test_cli_writes_the_pairs(tmp_path, capsys):
    argv = ["text-fairness", "--n", "4", "--responder", "rules"]
    assert main([*argv, "--output-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert all(a in out for a in ATTRIBUTES)
    assert (tmp_path / "application_pairs.csv").exists()
