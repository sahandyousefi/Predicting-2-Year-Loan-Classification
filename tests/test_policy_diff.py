import json

import pytest

from credit_risk.cli import main
from credit_risk.llm.client import MockLLM
from credit_risk.llm.policy_diff import (
    KINDS,
    Change,
    apply_edits,
    careless_responder,
    check_claim,
    evaluate_policy_diff,
    faithful_responder,
    numbers,
    revised_policy,
    structural_diff,
    summarize_changes,
    template_claim,
)

OLD = """# Policy

## POL-1 Scope
Applies to personal loans.

## POL-2 Debt burden
The debt ratio should not exceed 0.43. Exceptions need a documented reason.

## POL-3 Overrides
Override rates above 5 percent trigger a review.
"""
NEW = """# Policy

## POL-1 Scope and purpose
Applies to personal loans.

## POL-2 Debt burden
The debt ratio should not exceed 0.40. Exceptions need a documented reason. \
Savings above 10,000 count as a compensating factor.

## POL-4 Hardship
Borrowers in hardship are not reported for 3 months.
"""


@pytest.fixture(scope="module")
def changes():
    return structural_diff(OLD, NEW)


def test_numbers_ignore_ids():
    assert numbers("POL-4 changes from 5 to 3 in C2") == [5.0, 3.0]
    assert numbers("Income above 15,000 or 0.43") == [15000.0, 0.43]


def test_structural_diff_finds_each_kind(changes):
    kinds = [(c.section, c.kind) for c in changes]
    assert kinds == [
        ("POL-1", "renamed_section"),
        ("POL-2", "modified_sentence"),
        ("POL-2", "added_sentence"),
        ("POL-3", "removed_section"),
        ("POL-4", "added_section"),
    ]
    assert [c.id for c in changes] == ["C1", "C2", "C3", "C4", "C5"]
    assert changes[1].numeric == (0.43, 0.40)
    assert changes[2].numeric is None
    assert structural_diff(OLD, OLD) == []


def test_render_and_parse_round_trip(changes):
    user = "\n".join(c.render() for c in changes)
    claims = json.loads(faithful_responder("", user))["claims"]
    assert [c["changes"] for c in claims] == [[c.id] for c in changes]
    for claim, change in zip(claims, changes):
        assert claim["text"] == template_claim(change)


@pytest.mark.parametrize(
    "text, cited, problem",
    [
        ("The debt limit changed.", [], "no change cited"),
        ("The debt limit changed.", ["C9"], "unknown changes"),
        ("POL-3 lowers the debt ratio limit.", ["C2"], "sections not in cited"),
        ("The limit is now 0.38.", ["C2"], "numbers not in cited changes"),
        ("The limit moves from 0.40 to 0.43.", ["C2"], "'from 0.40 to 0.43'"),
        ("The debt ratio limit is raised to 0.40.", ["C2"], "direction contradicts"),
    ],
)
def test_check_claim_rejects(changes, text, cited, problem):
    result = check_claim(text, cited, changes)
    assert not result.accepted
    assert any(p.startswith(problem) for p in result.problems), result.problems


def test_check_claim_accepts_a_correct_claim(changes):
    text = "POL-2 lowers the maximum debt ratio from 0.43 to 0.40."
    assert check_claim(text, ["C2"], changes).accepted
    added = "POL-2 now counts savings above 10,000 as a compensating factor."
    assert check_claim(added, ["C3"], changes).accepted


def test_templates_pass_their_own_checks(changes):
    for change in changes:
        assert check_claim(template_claim(change), [change.id], changes).accepted
    other = Change("C1", "POL-9", "modified_sentence", "Review yearly.", "Review.")
    assert template_claim(other).startswith("POL-9 now states")


def test_omissions_are_filled_by_templates():
    def partial(system, user):
        return json.dumps(
            {"claims": [{"text": "POL-1 is renamed.", "changes": ["C1"]}]}
        )

    result = summarize_changes(OLD, NEW, MockLLM(partial))
    assert result.omitted == ["C2", "C3", "C4", "C5"]
    assert result.coverage == pytest.approx(0.2)
    assert [c.changes for c in result.template_claims] == [
        ("C2",),
        ("C3",),
        ("C4",),
        ("C5",),
    ]
    bad = summarize_changes(OLD, NEW, MockLLM(lambda s, u: "not json"))
    assert bad.errors and bad.coverage == 0 and len(bad.template_claims) == 5
    assert summarize_changes(OLD, OLD, MockLLM()).coverage == 1.0


def test_apply_edits():
    text = apply_edits(OLD, [{"old": "0.43", "new": "0.40"}, {"append": "## X-1 New"}])
    assert "0.40" in text and text.rstrip().endswith("## X-1 New")
    with pytest.raises(ValueError):
        apply_edits(OLD, [{"old": "loans", "new": "credit"}, {"old": "the", "new": ""}])


def test_scripted_revision():
    old, new = revised_policy()
    assert old != new and "POL-12" in new
    result, summary = evaluate_policy_diff()
    assert summary["diff_matches"] == 1.0 and summary["n_changes"] == 9
    assert summary["accepted_rate"] == 1.0 and summary["coverage"] == 1.0
    assert {c.kind for c in result.changes} == set(KINDS) - {"removed_section"}
    careless, rates = evaluate_policy_diff(responder=careless_responder)
    assert rates["accepted_rate"] == 0.0 and rates["omitted"] == 9
    faults = {
        json.loads(careless_responder("", c.render()))["claims"][0]["fault"]
        for c in result.changes
        if json.loads(careless_responder("", c.render()))["claims"]
    }
    assert {"direction", "swap", "invented_number", "unknown_change"} <= faults


def test_cli(tmp_path, capsys):
    assert main(["policy-diff"]) == 0
    out = capsys.readouterr().out
    assert '"coverage": 1.0' in out and "[accepted]" in out
    (tmp_path / "old.md").write_text(OLD)
    (tmp_path / "new.md").write_text(NEW)
    args = ["policy-diff", "--old", str(tmp_path / "old.md")]
    args += ["--new", str(tmp_path / "new.md"), "--provider", "careless"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "[template]" in out
