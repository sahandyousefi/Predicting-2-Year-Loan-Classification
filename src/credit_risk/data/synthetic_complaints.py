"""Synthetic customer complaints about credit decisions with known categories.

Each complaint is a short first-person text built from an opening line, one or
two statements of the issue and, with some probability, a sentence about a
second topic that is not the subject of the complaint. The categories follow
the rules a complaint would be routed under:

* ``adverse_action``: reasons for a denial missing, late or unclear
  (ECOA and Regulation B notice requirements);
* ``credit_reporting``: a decision based on inaccurate bureau information
  (FCRA accuracy and dispute rights);
* ``fair_lending``: a belief that the decision rested on a prohibited basis
  (ECOA);
* ``pricing_disclosure``: rate, APR or fees different from what was disclosed
  (TILA);
* ``privacy``: a credit report pulled or data shared without permission
  (FCRA permissible purpose, GLBA);
* ``application_handling``: delays, lost documents and unanswered requests.

Every category has plain statements, which use the words a keyword rule would
look for, and harder paraphrases that avoid them. ``hard_rate`` sets the share
of paraphrases. The texts measure classification on a known distribution;
they are not a sample of real complaints.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CATEGORIES: tuple[str, ...] = (
    "adverse_action",
    "credit_reporting",
    "fair_lending",
    "pricing_disclosure",
    "privacy",
    "application_handling",
)
_COMPLAINT_STREAM = 606

PRODUCTS = ("personal loan", "credit card", "auto loan", "line of credit")
OPENERS = (
    "I applied for a {product} with your bank last month.",
    "I am writing about my recent {product} application.",
    "This complaint concerns the {product} I applied for in the spring.",
    "My {product} application was handled by your online team.",
    "I have been a customer for {years} years and recently applied for a {product}.",
)

PLAIN: dict[str, tuple[str, ...]] = {
    "adverse_action": (
        "I was denied and never received a letter explaining the reasons.",
        "The denial notice did not list any specific reason for the decision.",
        "The only reason given for the denial was internal standards, "
        "which tells me nothing.",
        "I asked in writing why I was declined and got no statement of reasons.",
    ),
    "credit_reporting": (
        "The decision used my credit report, which shows a late payment I never made.",
        "My credit report lists an account that is not mine and it was used "
        "against me.",
        "The bureau shows a collection that was paid off years ago, and I "
        "have filed a dispute.",
        "There is an error on my credit report and the loan officer relied on it.",
    ),
    "fair_lending": (
        "I believe I was treated differently because of my national origin.",
        "The officer asked about my religion and then my application was declined.",
        "I think I was discriminated against because I am a woman.",
        "Applicants of my race in my area are denied far more often, and I "
        "believe this is discrimination.",
    ),
    "pricing_disclosure": (
        "The APR on my agreement is higher than the rate I was quoted.",
        "An origination fee appeared at closing that was never disclosed.",
        "The interest rate changed after approval without any notice.",
        "The disclosed monthly payment does not match the payment on my statement.",
    ),
    "privacy": (
        "You pulled my credit report without my permission.",
        "A hard inquiry appeared on my file although I never authorized it.",
        "My personal information was shared with a marketing company without consent.",
        "Someone at the branch shared my application details with my employer.",
    ),
    "application_handling": (
        "My application has been pending for six weeks with no update.",
        "The branch lost the documents I submitted twice.",
        "Nobody returns my calls about the status of my application.",
        "I was told a decision would take three days and it has been a month.",
    ),
}

HARD: dict[str, tuple[str, ...]] = {
    "adverse_action": (
        "All I got was a short email saying no, with nothing about what I "
        "could improve.",
        "Nobody can tell me what in my file led to the outcome.",
    ),
    "credit_reporting": (
        "The bureau file mixes me up with someone who has a similar name.",
        "Their file says I missed a payment in March but my bank statement "
        "proves otherwise.",
    ),
    "fair_lending": (
        "Once the officer heard my accent the tone of the meeting changed completely.",
        "My coworker with the same income and history was approved; the only "
        "difference between us is where our families come from.",
    ),
    "pricing_disclosure": (
        "What I am charged each month is not what the paperwork promised.",
        "The cost at signing was several hundred dollars more than the estimate.",
    ),
    "privacy": (
        "I started getting calls from other lenders the day after I applied, "
        "so my details went somewhere.",
        "I only asked for a quote and now there is an inquiry on my file.",
    ),
    "application_handling": (
        "Every time I call I am transferred and asked to send the same "
        "paperwork again.",
        "Weeks have passed and the portal still says in review.",
    ),
}

# Sentences about a second topic that is not what the complaint is about.
ASIDES: dict[str, tuple[str, ...]] = {
    "adverse_action": ("In the end the application was declined.",),
    "credit_reporting": ("I checked my credit report afterwards.",),
    "fair_lending": ("I want to be treated like any other customer.",),
    "pricing_disclosure": ("I was comparing rates with other banks.",),
    "privacy": ("I gave my personal information on the online form.",),
    "application_handling": ("It took a while to hear back.",),
}
CLOSERS = (
    "I would like this reviewed.",
    "Please look into this and respond.",
    "I expect a written answer.",
    "",
)


@dataclass
class ComplaintSample:
    """Complaint texts, their categories and whether a paraphrase was used."""

    texts: list[str]
    labels: list[str]
    hard: list[bool]


def make_complaints(
    n: int = 600,
    hard_rate: float = 0.3,
    aside_rate: float = 0.4,
    seed: int = 0,
    prior: dict[str, float] | None = None,
) -> ComplaintSample:
    """Generate complaints with known categories.

    Parameters
    ----------
    n : int
        Number of complaints.
    hard_rate : float
        Probability that the statement of the issue is a paraphrase without
        the category's usual words.
    aside_rate : float
        Probability of a sentence about another category's topic.
    seed : int
        Random seed.
    prior : dict, optional
        Category shares; uniform by default.
    """
    rng = np.random.default_rng([seed, _COMPLAINT_STREAM])
    weights = np.array([(prior or {}).get(c, 1.0) for c in CATEGORIES], dtype=float)
    weights /= weights.sum()
    texts, labels, hard = [], [], []
    for _ in range(n):
        category = CATEGORIES[rng.choice(len(CATEGORIES), p=weights)]
        is_hard = bool(rng.uniform() < hard_rate)
        pool = HARD[category] if is_hard else PLAIN[category]
        n_issue = 1 if is_hard else int(rng.integers(1, 3))
        issue = [pool[i] for i in rng.permutation(len(pool))[:n_issue]]
        opener = OPENERS[rng.integers(len(OPENERS))].format(
            product=PRODUCTS[rng.integers(len(PRODUCTS))],
            years=int(rng.integers(2, 15)),
        )
        body = [opener, *issue]
        if rng.uniform() < aside_rate:
            others = [c for c in CATEGORIES if c != category]
            other = others[rng.integers(len(others))]
            aside = ASIDES[other][rng.integers(len(ASIDES[other]))]
            body.insert(int(rng.integers(1, len(body) + 1)), aside)
        closer = CLOSERS[rng.integers(len(CLOSERS))]
        texts.append(" ".join([*body, closer]).strip())
        labels.append(category)
        hard.append(is_hard)
    return ComplaintSample(texts, labels, hard)
