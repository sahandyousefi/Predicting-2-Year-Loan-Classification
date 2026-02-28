import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.llm.claim_filter import (
    FILLERS,
    LabeledAnswer,
    claim_filter_study,
    claim_value,
    conformal_cutoff,
    filter_answer,
    labeled_answers,
    simulate_answers,
    unsupported_share,
)
from credit_risk.llm.policy_qa import ClaimScore, PolicyAnswer, content_words
from credit_risk.llm.retrieval import load_policy_corpus


@pytest.fixture(scope="module")
def chunks():
    return load_policy_corpus()


def _answers(n, seed=0):
    """Answers of three claims whose scores separate support imperfectly."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        supported = rng.uniform(size=3) < 0.7
        # Rounded scores give ties, which the cut-off must handle together.
        scores = np.clip(rng.normal(0.4 + 0.3 * supported, 0.2), 0, 1).round(1)
        out.append(LabeledAnswer(scores, supported))
    return out


@pytest.mark.parametrize("alpha", [0.03, 0.1, 0.2])
def test_cutoff_matches_a_direct_search(alpha):
    answers = _answers(80)
    n = len(answers)
    cutoff = conformal_cutoff(answers, alpha)
    candidates = np.unique(np.concatenate([[-1.0], *[a.scores for a in answers]]))
    feasible = [
        c
        for c in candidates
        if (sum(unsupported_share(a, c) for a in answers) + 1) / (n + 1) <= alpha
    ]
    assert cutoff == feasible[0]


def test_expected_risk_stays_below_alpha():
    alpha, n, risks = 0.1, 40, []
    test = _answers(3000, seed=10_000)
    for seed in range(300):
        cutoff = conformal_cutoff(_answers(n, seed), alpha)
        risks.append(np.mean([unsupported_share(a, cutoff) for a in test[:500]]))
    assert np.mean(risks) <= alpha
    # The method is not needlessly strict: the gap is of the order 1 / n.
    assert np.mean(risks) > alpha - 2.5 / n


def test_loss_cannot_rise_with_the_cutoff():
    for answer in _answers(20):
        losses = [unsupported_share(answer, c) for c in np.linspace(-1, 1, 41)]
        assert (np.diff(losses) <= 0).all()


def test_small_samples_show_nothing():
    assert conformal_cutoff(_answers(10), 0.05) == float("inf")
    assert conformal_cutoff([], 0.5) == float("inf")
    with pytest.raises(ValueError, match="alpha"):
        conformal_cutoff(_answers(10), 1.5)


def test_clean_calibration_keeps_every_claim():
    answers = [LabeledAnswer(np.array([0.0, 0.5]), np.array([True, True]))] * 50
    assert conformal_cutoff(answers, 0.1) == -1


def _claim(label="supported", coverage=0.8, missing=()):
    return ClaimScore("A claim", ("POL-1",), label, coverage, missing)


def test_hard_failures_score_zero():
    assert claim_value(_claim()) == 0.8
    assert claim_value(_claim("unsupported", 0.9, (36.0,))) == 0
    assert claim_value(_claim("invalid_citation", 0.0)) == 0
    # Low coverage alone is a soft failure and leaves the score visible.
    assert claim_value(_claim("unsupported", 0.5)) == 0.5


def test_filter_rebuilds_the_answer():
    claims = [_claim(coverage=0.9), _claim(coverage=0.4)]
    answer = PolicyAnswer("q", ["POL-1"], True, "A claim A claim", claims)
    kept = filter_answer(answer, 0.5)
    assert len(kept.claims) == 1 and kept.answer == "A claim" and kept.answerable
    empty = filter_answer(answer, 0.95)
    assert empty.claims == [] and empty.answer == "" and not empty.answerable
    assert len(answer.claims) == 2


def test_simulated_faults_score_as_designed(chunks):
    vocabulary = set().union(*(content_words(f"{c.title} {c.text}") for c in chunks))
    assert not vocabulary & content_words(" ".join(FILLERS))

    def scores(mix):
        answers = simulate_answers(chunks, 150, 0.5, mix, seed=1)
        return np.concatenate([a.scores[~a.supported] for a in answers])

    reversal, citation = scores((0, 0, 0, 1)), scores((0, 0, 1, 0))
    assert np.median(reversal) > 0.7 > 0.3 > np.median(citation)


def test_study_controls_the_risk_and_shift_breaks_it(chunks):
    table = claim_filter_study(
        chunks, alphas=(0.05,), sizes=(200,), n_test=800, repeats=30
    ).set_index("rule")
    row = table.loc["conformal"]
    assert row["unsupported_shown"] <= 0.055
    assert row["unsupported_shown_shifted"] > 0.06
    assert table.loc["none", "supported_kept"] == 1
    assert table.loc["none", "unsupported_shown"] == pytest.approx(0.25, abs=0.03)


def test_cutoff_from_a_table_of_reviewed_claims(tmp_path, capsys):
    frame = pd.concat(
        [
            pd.DataFrame({"answer": i, "score": a.scores, "supported": a.supported})
            for i, a in enumerate(_answers(60))
        ]
    )
    assert conformal_cutoff(labeled_answers(frame), 0.1) == conformal_cutoff(
        _answers(60), 0.1
    )
    with pytest.raises(ValueError, match="missing columns"):
        labeled_answers(frame[["answer"]])
    path = tmp_path / "claims.csv"
    frame.to_csv(path, index=False)
    assert main(["claim-filter", "--labels", str(path), "--alpha", "0.1"]) == 0
    assert "| 0.1 | 60 |" in capsys.readouterr().out


def test_question_answering_shows_claims_above_the_cutoff(capsys):
    question = "What is the maximum debt ratio for a new unsecured loan?"
    args = ["policy-qa", "--question", question, "--claim-cutoff"]
    assert main([*args, "0.5"]) == 0
    assert "0.43" in capsys.readouterr().out
    assert main([*args, "1"]) == 0
    assert "0 of" in capsys.readouterr().out
