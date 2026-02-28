"""Claim filtering for policy answers with a bound on what slips through.

An answer is a list of claims, each scored against the section it cites, and
claims with a low score are removed before the answer is shown. The cut-off is
usually set by hand. Conformal risk control (Angelopoulos et al., 2024)
chooses it from answers whose claims were labeled by a reviewer, such that

    E[unsupported claims shown / claims in the answer] <= alpha

for a new answer exchangeable with the labeled ones. The bound holds in finite
samples and for any score; a poor score costs supported claims, not validity.
The loss is divided by all claims of the answer and not by those shown, because
the method needs a loss that cannot rise when the cut-off does.

The study uses simulated answers: policy sentences reworded to a varying
degree, mixed with four kinds of unsupported claims.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from credit_risk.llm.policy_qa import (
    ClaimScore,
    PolicyAnswer,
    content_words,
    score_claim,
)
from credit_risk.llm.retrieval import Chunk

FAULTS = ("number", "invented", "citation", "reversal")
FAULT_MIX = (0.35, 0.3, 0.2, 0.15)
# Words that occur in no policy section, used to reword supported claims.
FILLERS = (
    "lender",
    "client",
    "staff",
    "typically",
    "generally",
    "relevant",
    "institute",
    "consequently",
    "person",
    "situation",
)
_WORD = re.compile(r"[A-Za-z][A-Za-z-]*")
_NUMBER = re.compile(r"\d[\d,.]*\d|\d")


def claim_value(claim: ClaimScore) -> float:
    """Score of a claim: word coverage, or zero after a hard failure.

    A missing or invalid citation and a number absent from the cited text are
    hard failures.
    """
    if claim.label in ("no_citation", "invalid_citation") or claim.missing_numbers:
        return 0.0
    return claim.coverage


@dataclass(frozen=True)
class LabeledAnswer:
    """Claim scores of one answer and the reviewer's verdict on each claim."""

    scores: np.ndarray
    supported: np.ndarray

    def __post_init__(self) -> None:
        if len(self.scores) != len(self.supported) or len(self.scores) == 0:
            raise ValueError("an answer needs one verdict per claim")


def unsupported_share(answer: LabeledAnswer, cutoff: float) -> float:
    """Unsupported claims shown, as a share of all claims of the answer."""
    return float(np.mean((answer.scores > cutoff) & ~answer.supported))


def conformal_cutoff(answers: Sequence[LabeledAnswer], alpha: float) -> float:
    """Smallest cut-off that controls the expected unsupported share.

    Claims with a score above the cut-off are shown. With ``n`` answers and
    mean loss ``R`` the condition is ``(n R + 1) / (n + 1) <= alpha``. Returns
    infinity, which shows nothing, if ``n`` is too small for ``alpha``.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    n = len(answers)
    if n == 0 or 1 / (n + 1) > alpha:
        return float("inf")
    scores = np.concatenate([a.scores for a in answers])
    weight = np.concatenate([~a.supported / len(a.scores) for a in answers])
    order = np.argsort(scores, kind="stable")
    scores, weight = scores[order], weight[order]
    # Total loss at a cut-off equal to each score, where ties are removed too.
    last = np.searchsorted(scores, scores, side="right")
    loss = np.append(np.cumsum(weight[::-1])[::-1], 0.0)[last]
    # A cut-off of -1 keeps every claim, since scores are not negative.
    cutoffs = np.concatenate([[-1.0], scores])
    total = np.concatenate([[weight.sum()], loss])
    feasible = total + 1 <= alpha * (n + 1) + 1e-12
    return float(cutoffs[feasible.argmax()])


def filter_answer(answer: PolicyAnswer, cutoff: float) -> PolicyAnswer:
    """The answer with the claims above ``cutoff`` and the text made of them.

    An answer left without claims is returned as not answerable.
    """
    kept = [c for c in answer.claims if claim_value(c) > cutoff]
    return replace(
        answer,
        claims=kept,
        answer=" ".join(c.text for c in kept),
        answerable=bool(kept) and answer.answerable,
    )


def _reword(
    text: str, share: float, pool: Sequence[str], rng: np.random.Generator
) -> str:
    """Replace each content word by a word of ``pool`` with chance ``share``."""

    def swap(match: re.Match[str]) -> str:
        word = match.group(0)
        if content_words(word) and rng.uniform() < share:
            return str(rng.choice(pool))
        return word

    return _WORD.sub(swap, text)


def _change_number(text: str, rng: np.random.Generator) -> str:
    found = list(_NUMBER.finditer(text))
    match = found[rng.integers(len(found))]
    value = float(match.group(0).replace(",", ""))
    new = f"{value * rng.choice([0.5, 1.5, 2.5]) + 1:g}"
    return text[: match.start()] + new + text[match.end() :]


def simulate_answers(
    chunks: Sequence[Chunk],
    n: int,
    unsupported_rate: float = 0.25,
    fault_mix: Sequence[float] = FAULT_MIX,
    seed: int = 0,
) -> list[LabeledAnswer]:
    """Answers of two to six claims, scored by the claim check.

    Supported claims are policy sentences with up to half of their content
    words replaced. Unsupported ones change a number, replace most words by
    those of other sections, cite the wrong section, or reverse the rule with
    its words unchanged. The unsupported rate varies between answers.
    """
    if not 0 < unsupported_rate < 1:
        raise ValueError("unsupported_rate must be in (0, 1)")
    rng = np.random.default_rng(seed)
    sections = {c.id: c for c in chunks}
    sentences = [
        (c.id, s) for c in chunks for s in re.split(r"(?<=[.!?])\s+", c.text) if s
    ]
    words = {
        c.id: sorted(
            {
                w.lower()
                for o in chunks
                if o.id != c.id
                for w in _WORD.findall(o.text)
                if content_words(w)
            }
        )
        for c in chunks
    }
    ids = list(sections)
    mix = np.asarray(fault_mix, dtype=float) / np.sum(fault_mix)
    answers = []
    for _ in range(n):
        rate = rng.beta(4 * unsupported_rate, 4 * (1 - unsupported_rate))
        scores, supported = [], []
        for _ in range(rng.integers(2, 7)):
            cid, text = sentences[rng.integers(len(sentences))]
            good = bool(rng.uniform() >= rate)
            reworded = _reword(text, rng.uniform(0, 0.5), FILLERS, rng)
            if not good:
                fault = rng.choice(FAULTS, p=mix)
                if fault == "number" and _NUMBER.search(text):
                    reworded = _change_number(reworded, rng)
                elif fault == "citation":
                    cid = str(rng.choice([i for i in ids if i != cid]))
                elif fault == "reversal":
                    reworded = f"It is not the case that {reworded}"
                else:
                    reworded = _reword(text, rng.uniform(0.4, 0.9), words[cid], rng)
            scores.append(claim_value(score_claim(reworded, [cid], sections)))
            supported.append(good)
        answers.append(LabeledAnswer(np.array(scores), np.array(supported)))
    return answers


def labeled_answers(claims: pd.DataFrame) -> list[LabeledAnswer]:
    """Answers from a table with ``answer``, ``score`` and ``supported``."""
    missing = {"answer", "score", "supported"} - set(claims.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    return [
        LabeledAnswer(
            part["score"].to_numpy(dtype=float), part["supported"].to_numpy(dtype=bool)
        )
        for _, part in claims.groupby("answer", sort=False)
    ]


def _outcome(answers: Sequence[LabeledAnswer], cutoff: float) -> dict[str, float]:
    shown = [a.scores > cutoff for a in answers]
    kept_good = sum(int((s & a.supported).sum()) for s, a in zip(shown, answers))
    kept = sum(int(s.sum()) for s in shown)
    good = sum(int(a.supported.sum()) for a in answers)
    return {
        "unsupported_shown": float(
            np.mean([unsupported_share(a, cutoff) for a in answers])
        ),
        "unsupported_among_shown": 1 - kept_good / kept if kept else 0.0,
        "supported_kept": kept_good / good,
        "answers_emptied": float(np.mean([not s.any() for s in shown])),
    }


def claim_filter_study(
    chunks: Sequence[Chunk],
    alphas: Sequence[float] = (0.02, 0.05, 0.1),
    sizes: Sequence[int] = (50, 200, 1000),
    fixed: float = 0.6,
    shifted_mix: Sequence[float] = (0.2, 0.2, 0.2, 0.4),
    n_test: int = 2000,
    repeats: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare the hand-set cut-off with conformal ones.

    Calibration samples are drawn from a pool of simulated answers, and every
    cut-off is applied to the same test answers and to answers with more
    reversed rules (``shifted_mix``), on which the bound need not hold. Values
    are means over ``repeats`` calibration samples, except for the cut-off, a
    median. ``samples_over_alpha`` is the share of calibration samples whose
    cut-off exceeds the bound on the test answers; the method controls the
    mean over samples and not this share.
    """
    pool = simulate_answers(chunks, max(4 * max(sizes), 2000), seed=seed)
    test = simulate_answers(chunks, n_test, seed=seed + 1)
    shifted = simulate_answers(chunks, n_test, fault_mix=shifted_mix, seed=seed + 2)
    rng = np.random.default_rng(seed)

    def describe(cutoffs: np.ndarray, alpha: float = np.nan) -> dict[str, float]:
        values, counts = np.unique(cutoffs, return_counts=True)
        rows = []
        for c in values:
            row = {"cutoff": c, **_outcome(test, c)}
            row["unsupported_shown_shifted"] = _outcome(shifted, c)["unsupported_shown"]
            rows.append(row)
        table = pd.DataFrame(rows)
        means = {k: float(np.average(table[k], weights=counts)) for k in table}
        over = np.average(table["unsupported_shown"] > alpha, weights=counts)
        means["samples_over_alpha"] = np.nan if np.isnan(alpha) else float(over)
        return {**means, "cutoff": float(np.median(cutoffs))}

    # Coverage of at least ``fixed`` passes the rule of the claim check.
    rows = [
        {"rule": "none", **describe(np.array([-1.0]))},
        {"rule": "fixed", **describe(np.array([np.nextafter(fixed, 0)]))},
    ]
    for alpha in alphas:
        for n in sizes:
            cutoffs = np.array(
                [
                    conformal_cutoff(
                        [pool[i] for i in rng.choice(len(pool), n, replace=False)],
                        alpha,
                    )
                    for _ in range(repeats)
                ]
            )
            rows.append(
                {
                    "rule": "conformal",
                    "alpha": alpha,
                    "n": n,
                    **describe(cutoffs, alpha),
                }
            )
    columns = ["rule", "alpha", "n", "cutoff"]
    table = pd.DataFrame(rows)
    return table[columns + [c for c in table if c not in columns]]
