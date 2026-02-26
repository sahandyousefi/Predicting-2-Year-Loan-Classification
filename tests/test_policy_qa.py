import json

import numpy as np
import pytest

from credit_risk.llm.client import MockLLM
from credit_risk.llm.policy_qa import (
    answer_question,
    content_words,
    evaluate_policy_qa,
    extractive_responder,
    llm_judge,
    load_policy_questions,
    score_claim,
)
from credit_risk.llm.retrieval import TfidfRetriever, load_policy_corpus


@pytest.fixture(scope="module")
def corpus():
    return {c.id: c for c in load_policy_corpus()}


@pytest.fixture(scope="module")
def retriever():
    return TfidfRetriever(load_policy_corpus())


def _reply(claims, answerable=True):
    def respond(system, user):
        return json.dumps({"answerable": answerable, "answer": "", "claims": claims})

    return respond


def test_content_words_drop_stop_words_and_stem():
    assert content_words("The analysts are reviewing loans") == {
        "analyst",
        "review",
        "loan",
    }


def test_supported_claim(corpus):
    score = score_claim(
        "The debt ratio should not exceed 0.43 for a new unsecured loan.",
        ["POL-5"],
        corpus,
    )
    assert score.label == "supported"


def test_changed_threshold_is_unsupported(corpus):
    score = score_claim(
        "The debt ratio should not exceed 0.50 for a new unsecured loan.",
        ["POL-5"],
        corpus,
    )
    assert score.label == "unsupported"
    assert score.missing_numbers == (0.5,)


def test_claim_citing_wrong_section_is_unsupported(corpus):
    score = score_claim(
        "The debt ratio should not exceed 0.43 for a new unsecured loan.",
        ["POL-11"],
        corpus,
    )
    assert score.label == "unsupported"


def test_citation_labels(corpus):
    assert score_claim("Anything.", [], corpus).label == "no_citation"
    assert score_claim("Anything.", ["POL-99"], corpus).label == "invalid_citation"


def test_answer_rejects_citation_outside_retrieved(retriever):
    claims = [
        {"text": "PSI above 0.25 triggers an investigation.", "citations": ["POL-11"]}
    ]
    result = answer_question(
        "What is the maximum debt ratio?", retriever, MockLLM(_reply(claims)), k=2
    )
    assert "POL-11" not in result.retrieved
    assert result.claims[0].label == "invalid_citation"
    assert result.faithfulness == 0.0


def test_answer_scores_each_claim(retriever):
    claims = [
        {
            "text": "Income above 15,000 per month requires two documents.",
            "citations": ["POL-6"],
        },
        {
            "text": "Income above 10,000 per month requires two documents.",
            "citations": ["POL-6"],
        },
    ]
    result = answer_question(
        "Which income needs two documents?", retriever, MockLLM(_reply(claims))
    )
    assert [c.label for c in result.claims] == ["supported", "unsupported"]
    assert result.faithfulness == 0.5
    assert result.prompt_fingerprint


def test_invalid_json_and_missing_claims(retriever):
    bad = answer_question("Who can apply?", retriever, MockLLM(lambda s, u: "no"))
    assert bad.errors and bad.answerable is None
    empty = answer_question("Who can apply?", retriever, MockLLM(_reply([])))
    assert "answerable without claims" in empty.errors


def test_judge_can_veto_lexically_supported_claim(retriever):
    claims = [
        {
            "text": "Two or more payments 90 days past due do not lead to a decline.",
            "citations": ["POL-3"],
        }
    ]
    client = MockLLM(_reply(claims))
    question = "What happens after two payments 90 days past due?"
    lexical = answer_question(question, retriever, client)
    assert lexical.claims[0].label == "supported"
    judge = llm_judge(MockLLM(lambda s, u: '{"verdict": "unsupported"}'))
    judged = answer_question(question, retriever, client, judge=judge)
    assert judged.claims[0].label == "unsupported"


def test_extractive_baseline_on_eval_set(retriever):
    questions = load_policy_questions()
    assert any(not q["relevant"] for q in questions)
    client = MockLLM(extractive_responder(), model="extractive")
    summary, rows = evaluate_policy_qa(client, retriever, questions)
    assert summary["n_questions"] == len(questions) == len(rows)
    assert summary["claim_faithfulness"] == 1.0
    assert summary["format_compliance"] == 1.0
    assert summary["abstention_rate"] >= 0.75
    assert summary["fact_recall"] > 0.5


def test_unfaithful_model_scores_low(retriever):
    def inflate(system, user):
        reply = json.loads(extractive_responder()(system, user))
        for claim in reply["claims"]:
            claim["text"] = claim["text"].replace("0.", "0.9")
            claim["text"] = claim["text"].replace("5 percent", "7 percent")
        return json.dumps(reply)

    honest, _ = evaluate_policy_qa(MockLLM(extractive_responder()), retriever)
    altered, _ = evaluate_policy_qa(MockLLM(inflate), retriever)
    assert altered["claim_faithfulness"] < honest["claim_faithfulness"]


def test_cli_policy_qa(capsys):
    from credit_risk.cli import main

    assert main(["policy-qa"]) == 0
    assert "claim_faithfulness" in capsys.readouterr().out
    assert (
        main(
            [
                "policy-qa",
                "--question",
                "What PSI on a key input triggers an investigation?",
            ]
        )
        == 0
    )
    assert "[supported]" in capsys.readouterr().out


def test_full_context_returns_every_section():
    from credit_risk.llm.policy_qa import FullContext

    chunks = load_policy_corpus()
    assert [c.id for c, _ in FullContext(chunks).search("anything", k=1)] == [
        c.id for c in chunks
    ]


def test_answer_correct_rule():
    from credit_risk.llm.policy_qa import answer_correct

    covered = {"answerable_gold": True, "answered": True, "fact_recall": 1.0}
    assert answer_correct(covered)
    assert not answer_correct({**covered, "fact_recall": 0.5})
    assert answer_correct({"answerable_gold": False, "answered": False})
    assert not answer_correct({"answerable_gold": False, "answered": True})


def test_context_study_trades_tokens_for_recall():
    from credit_risk.llm.policy_qa import context_recall, context_study
    from credit_risk.llm.retrieval import BM25Retriever

    chunks = load_policy_corpus()
    bm25 = BM25Retriever(chunks)
    paraphrase = [{"question": "All my cards are maxed out", "relevant": ["POL-4"]}]
    table = context_study(
        MockLLM(extractive_responder()),
        {"bm25": bm25},
        chunks,
        ks=(1, 3),
        paraphrases=paraphrase,
    ).set_index("context")
    full = table.loc["full policy"]
    assert full["context recall"] == 1.0 and full["context recall, paraphrases"] == 1.0
    assert (table.loc["bm25", "prompt tokens"] < full["prompt tokens"]).all()
    assert np.isnan(context_recall(bm25, [{"question": "x", "relevant": []}], 3))
