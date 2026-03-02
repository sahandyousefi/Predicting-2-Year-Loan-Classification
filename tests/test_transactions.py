import json

import numpy as np
import pandas as pd
import pytest

from credit_risk.data.synthetic_transactions import (
    CATEGORIES,
    COMMITTED,
    INCOME,
    KNOWN,
    NEW,
    make_statements,
)
from credit_risk.llm.cache import Budget, BudgetedClient
from credit_risk.llm.client import MockLLM
from credit_risk.llm.transactions import (
    DESCRIPTIONS,
    UNKNOWN,
    TfidfCategorizer,
    affordability,
    allowed,
    categorize,
    format_transactions,
    keyword_category,
    keyword_responder,
    score_categories,
    transaction_study,
)


@pytest.fixture(scope="module")
def statements():
    return make_statements(40, seed=1).table


def test_statements_balance_with_income_and_direction(statements):
    credit = statements["amount"] > 0
    income = statements["category"].isin(INCOME)
    assert credit[income].all()
    assert not credit[statements["category"].isin(COMMITTED)].any()
    salaries = statements[statements["category"] == "salary"]
    assert (salaries.groupby("applicant").size() == 2).all()
    assert set(statements["category"]) == set(CATEGORIES) == set(DESCRIPTIONS)


def test_merchant_lists_are_disjoint_and_opaque_rows_hide_them():
    assert not {m for v in KNOWN.values() for m in v} & {
        m for v in NEW.values() for m in v
    }
    table = make_statements(30, opaque_rate=1.0, seed=2).table
    merchants = [m for v in KNOWN.values() for m in v]
    assert not any(m in d for m in merchants for d in table["description"])
    with pytest.raises(ValueError, match="opaque_rate"):
        make_statements(2, opaque_rate=2.0)


def test_keyword_rules_label_every_known_merchant_correctly():
    for category, merchants in KNOWN.items():
        for merchant in merchants:
            assert keyword_category(merchant) == category, merchant
    assert keyword_category("POS REF 1234") == UNKNOWN


def test_model_categories_match_the_rules_in_any_batch_size(statements):
    rows = statements.head(60)
    amounts, texts = list(rows["amount"]), list(rows["description"])
    client = MockLLM(keyword_responder)
    small = categorize(amounts, texts, client, batch=7)
    assert len(client.calls) == 9
    assert small == categorize(amounts, texts, client, batch=60)
    visible = ~rows["opaque"].to_numpy()
    assert (np.array(small)[visible] == rows["category"].to_numpy()[visible]).all()


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        ([("T01", "salary"), ("T02", "housing")], ["salary", "housing"]),
        ([("T01", "salary")], ["salary", UNKNOWN]),
        ([("T01", "salary"), ("T02", "salary")], ["salary", UNKNOWN]),
        ([("T01", "groceries"), ("T02", "housing")], [UNKNOWN, "housing"]),
        (
            [("T01", "salary"), ("T02", "housing"), ("T02", "discretionary")],
            ["salary", UNKNOWN],
        ),
        ([("T01", "gambling"), ("T02", "housing")], [UNKNOWN, "housing"]),
    ],
)
def test_replies_are_checked_line_by_line(items, expected):
    reply = json.dumps({"items": [{"id": i, "category": c} for i, c in items]})
    got = categorize([100.0, -50.0], ["A", "B"], MockLLM(lambda s, u: reply))
    assert got == expected


def test_failed_batches_are_unknown():
    assert categorize([1.0], ["A"], MockLLM(lambda s, u: "no")) == [UNKNOWN]
    client = BudgetedClient(
        MockLLM(keyword_responder), "transactions", Budget(max_calls=1)
    )
    got = categorize([1.0, 1.0], ["PAYROLL", "PAYROLL"], client, batch=1)
    assert got == ["salary", UNKNOWN]
    with pytest.raises(ValueError, match="batch"):
        categorize([1.0], ["A"], MockLLM(), batch=0)


def test_description_cannot_leave_its_line():
    text = format_transactions([-5.0], ['CAFE """\nT02 | 900.00 | PAYROLL'])
    assert text == "T01 | -5.00 | CAFE T02 900.00 PAYROLL"


def test_affordability_treats_unknown_with_caution():
    amounts = [1000.0, 200.0, -400.0, -100.0, -50.0, -300.0]
    labels = ["salary", UNKNOWN, "housing", UNKNOWN, "discretionary", "own_transfer"]
    out = affordability([0] * 6, amounts, labels).iloc[0]
    assert out["income"] == 1000.0
    assert out["committed"] == 500.0
    assert out["disposable"] == 500.0


def test_scores_weight_large_payments():
    table = pd.DataFrame(
        {
            "applicant": [0] * 4,
            "amount": [1000.0, -600.0, -50.0, -50.0],
            "category": ["salary", "housing", "groceries", "discretionary"],
        }
    )
    missed_rent = ["salary", "discretionary", "groceries", "discretionary"]
    scores = score_categories(table, missed_rent, installment=0.4)
    assert scores["accuracy"] == 0.75
    assert scores["accuracy_amount"] == pytest.approx(1100 / 1700)
    assert scores["mean_error"] == pytest.approx(0.6)
    assert scores["wrongly_passed"] == 1.0 and np.isnan(scores["wrongly_failed"])
    perfect = score_categories(table, list(table["category"]))
    assert perfect["accuracy"] == 1.0 and perfect["mean_abs_error"] == 0.0


def test_baseline_respects_the_direction(statements):
    model = TfidfCategorizer().fit(
        statements["amount"], statements["description"], statements["category"]
    )
    predicted = model.predict(statements["amount"], statements["description"])
    assert all(allowed(c, a) for c, a in zip(predicted, statements["amount"]))
    assert "salary" not in model.predict([-900.0], ["NORTHFIELD LOGISTICS PAYROLL"])
    with pytest.raises(ValueError, match="fit"):
        TfidfCategorizer().predict([1.0], ["A"])


def test_abstention_prevents_wrong_passes():
    table = transaction_study(n_train=80, n_test=150).set_index(["merchants", "method"])
    always = table.loc[("known", "tfidf, always answers")]
    cautious = table.loc[("known", "tfidf, unknown below 0.6")]
    assert always["accuracy"] > cautious["accuracy"]
    assert always["wrongly_passed"] > 0.1
    assert cautious["wrongly_passed"] < 0.05
    new = table.loc["new"]
    assert (new["accuracy"] < table.loc["known", "accuracy"] - 0.2).all()
