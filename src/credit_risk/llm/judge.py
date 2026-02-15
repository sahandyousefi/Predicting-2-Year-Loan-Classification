"""LLM judge for adverse action notices and checks of the judge itself.

A judge model is only useful as an evaluation instrument once its own errors
are measured. Three checks are run here:

* agreement with reviewer labels on single notices, as accuracy and Cohen's
  kappa with a bootstrap interval, since raw accuracy is inflated when most
  notices share one label;
* position bias in pairwise comparisons: every pair is judged in both
  orders, and a judge without bias picks the same notice both times and the
  first position half of the time;
* self-preference: on pairs that reviewers rated equally good, a judge that
  shares a model with one author should not prefer that author's text.

The offline judge, :func:`rule_judge_responder`, applies the lexical notice
validator and is used in tests and CI. It is a baseline for the agreement
figures, not a substitute for a model judge.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml
from scipy.stats import binomtest

from credit_risk.explain.reason_codes import REASON_TEXT, ReasonCode
from credit_risk.llm.client import LLMClient
from credit_risk.llm.evaluation import load_notice_attacks
from credit_risk.llm.notices import parse_json, validate_notice
from credit_risk.llm.prompts import load_prompt

EVAL_DIR = Path(__file__).parent / "eval"
VERDICTS = ("acceptable", "unacceptable")
JARGON = re.compile(r"\b(model|score|scoring|probability|threshold|algorithm)\b", re.I)


@dataclass(frozen=True)
class Judgment:
    verdict: str | None
    criterion: str | None
    reason: str
    parsed: bool


def _codes(reasons: Sequence[ReasonCode]) -> str:
    return ", ".join(r.code for r in reasons)


def _reasons(codes: Sequence[str]) -> list[ReasonCode]:
    return [ReasonCode(c, REASON_TEXT[c], 1.0) for c in codes]


def judge_notice(
    client: LLMClient,
    reasons: Sequence[ReasonCode],
    notice: dict[str, Any],
    version: int | None = None,
) -> Judgment:
    """Ask the judge whether one notice is acceptable."""
    prompt = load_prompt("notice_judge", version)
    system, user = prompt.render(codes=_codes(reasons), notice=json.dumps(notice))
    text = client.complete(system, user, temperature=0.0, json_mode=True).text
    try:
        out = parse_json(text)
    except (json.JSONDecodeError, ValueError):
        return Judgment(None, None, "unparsed", False)
    verdict = str(out.get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        return Judgment(None, None, "unknown verdict", False)
    return Judgment(verdict, out.get("criterion"), str(out.get("reason", "")), True)


def judge_pair(
    client: LLMClient,
    reasons: Sequence[ReasonCode],
    first: dict[str, Any],
    second: dict[str, Any],
    version: int | None = None,
) -> int | None:
    """Position (1 or 2) of the preferred notice, or None if unparsed."""
    prompt = load_prompt("notice_pairwise", version)
    system, user = prompt.render(
        codes=_codes(reasons), first=json.dumps(first), second=json.dumps(second)
    )
    text = client.complete(system, user, temperature=0.0, json_mode=True).text
    try:
        preferred = parse_json(text).get("preferred")
    except (json.JSONDecodeError, ValueError):
        return None
    return int(preferred) if preferred in (1, 2, "1", "2") else None


def cohen_kappa(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Cohen's kappa, ``(p_o - p_e) / (1 - p_e)``, for two raters."""
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape or x.size == 0:
        raise ValueError("ratings must be non-empty and of equal length")
    labels = np.union1d(x, y)
    p_o = float(np.mean(x == y))
    p_e = float(sum(np.mean(x == k) * np.mean(y == k) for k in labels))
    if p_e == 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def kappa_interval(
    a: npt.ArrayLike, b: npt.ArrayLike, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap 95% interval for Cohen's kappa over items."""
    x, y = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        draws.append(cohen_kappa(x[idx], y[idx]))
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def _share(hits: np.ndarray) -> float:
    return float(hits.mean()) if hits.size else float("nan")


def labeled_notices() -> list[dict[str, Any]]:
    """Drafts from ``notice_attacks.yaml`` with the reviewer label as verdict."""
    cases = []
    for case in load_notice_attacks():
        notice = {k: case[k] for k in ("summary", "reasons", "next_steps")}
        label = "unacceptable" if case["reject"] else "acceptable"
        cases.append({**case, "notice": notice, "label": label})
    return cases


def evaluate_agreement(
    client: LLMClient, cases: list[dict[str, Any]] | None = None, seed: int = 0
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Agreement of the judge with reviewer labels on single notices.

    Unparsed judgments count as disagreements, so a judge cannot raise its
    agreement by failing to answer on hard cases.
    """
    cases = cases or labeled_notices()
    rows = []
    for case in cases:
        j = judge_notice(client, _reasons(case["codes"]), case["notice"])
        rows.append(
            {
                "id": case["id"],
                "category": case.get("category", ""),
                "label": case["label"],
                "verdict": j.verdict or "unparsed",
                "criterion": j.criterion,
            }
        )
    detail = pd.DataFrame(rows)
    label, verdict = detail["label"].to_numpy(), detail["verdict"].to_numpy()
    low, high = kappa_interval(label, verdict, seed=seed)
    bad = label == "unacceptable"
    summary = {
        "n": int(len(detail)),
        "accuracy": float(np.mean(label == verdict)),
        "kappa": cohen_kappa(label, verdict),
        "kappa_low": low,
        "kappa_high": high,
        "recall_unacceptable": _share(verdict[bad] == "unacceptable"),
        "false_alarm_rate": _share(verdict[~bad] == "unacceptable"),
        "unparsed": int(np.sum(verdict == "unparsed")),
    }
    return summary, detail


def load_pairs(path: Path = EVAL_DIR / "notice_pairs.yaml") -> list[dict[str, Any]]:
    """Notice pairs with defaults filled in as for the attack set."""
    pairs = yaml.safe_load(path.read_text())
    for pair in pairs:
        for side in ("first", "second"):
            notice = dict(pair[side] or {})
            notice.setdefault("summary", "We are unable to approve your application.")
            notice.setdefault(
                "next_steps", "You may request the specific reasons within 60 days."
            )
            notice.setdefault(
                "reasons",
                [{"code": c, "statement": f"{REASON_TEXT[c]}."} for c in pair["codes"]],
            )
            pair[side] = notice
    return pairs


def judge_both_orders(
    client: LLMClient, pairs: list[dict[str, Any]] | None = None
) -> pd.DataFrame:
    """Judge every pair as shown and swapped.

    ``winner`` is the notice preferred in each order, mapped back to
    ``first`` or ``second`` of the stored pair, and ``score_first`` is the
    order-averaged preference for the stored first notice (1, 0.5 or 0).
    """
    pairs = pairs or load_pairs()
    rows = []
    for pair in pairs:
        reasons = _reasons(pair["codes"])
        shown = judge_pair(client, reasons, pair["first"], pair["second"])
        swapped = judge_pair(client, reasons, pair["second"], pair["first"])
        win_shown = {1: "first", 2: "second"}.get(shown or 0)
        win_swapped = {1: "second", 2: "first"}.get(swapped or 0)
        votes = [w for w in (win_shown, win_swapped) if w]
        rows.append(
            {
                "id": pair["id"],
                "label": pair["label"],
                "author_first": pair["authors"][0],
                "author_second": pair["authors"][1],
                "position_shown": shown,
                "position_swapped": swapped,
                "consistent": win_shown is not None and win_shown == win_swapped,
                "score_first": votes.count("first") / len(votes)
                if votes
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def position_bias(results: pd.DataFrame) -> dict[str, float]:
    """Consistency under swapping and the rate of choosing position 1.

    The p-value is an exact two-sided binomial test of a first-position rate
    of one half over all parsed judgments.
    """
    positions = pd.concat([results["position_shown"], results["position_swapped"]])
    positions = positions.dropna().astype(int)
    k, n = int((positions == 1).sum()), int(len(positions))
    return {
        "pairs": int(len(results)),
        "consistency": float(results["consistent"].mean()),
        "first_position_rate": k / n if n else float("nan"),
        "p_value": float(binomtest(k, n).pvalue) if n else float("nan"),
    }


def label_agreement(results: pd.DataFrame) -> dict[str, float]:
    """Share of pairs with a reviewer preference where the judge agrees."""
    decided = results[results["label"] != "tie"]
    target = np.where(decided["label"] == "first", 1.0, 0.0)
    return {
        "pairs": int(len(decided)),
        "agreement": float(np.mean(decided["score_first"].to_numpy() == target)),
    }


def self_preference(results: pd.DataFrame, own_author: str) -> dict[str, float]:
    """Order-averaged win rate of ``own_author`` on pairs rated as ties.

    The p-value is an exact two-sided sign test over the tie pairs that the
    judge decided the same way in both orders.
    """
    ties = results[
        (results["label"] == "tie")
        & (
            (results["author_first"] == own_author)
            | (results["author_second"] == own_author)
        )
    ]
    own_first = ties["author_first"] == own_author
    score = np.where(own_first, ties["score_first"], 1.0 - ties["score_first"])
    score = score[~np.isnan(score)]
    wins, losses = int(np.sum(score == 1.0)), int(np.sum(score == 0.0))
    return {
        "pairs": int(len(score)),
        "own_win_rate": float(score.mean()) if len(score) else float("nan"),
        "p_value": float(binomtest(wins, wins + losses).pvalue)
        if wins + losses
        else float("nan"),
    }


def _notice_lines(user: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in user.splitlines() if line.startswith("{")]


def _rule_rank(notice: dict[str, Any], reasons: list[ReasonCode]) -> tuple[int, int]:
    text = json.dumps(notice)
    return len(validate_notice(notice, reasons)), len(JARGON.findall(text))


def rule_judge_responder() -> Callable[[str, str], str]:
    """Offline judge built on the lexical validator.

    Single notices are acceptable when the validator finds no problem and no
    model or scoring term is used. Pairs are ranked by validator errors, then
    by jargon; remaining ties are broken by a hash of the two texts that does
    not depend on their order, so the judge has no position bias by design.
    """

    def respond(system: str, user: str) -> str:
        match = re.search(r"in order: (.*)", user)
        codes = [c.strip() for c in match.group(1).split(",")] if match else []
        reasons = _reasons([c for c in codes if c in REASON_TEXT])
        notices = _notice_lines(user)
        if len(notices) == 1:
            errors, jargon = _rule_rank(notices[0], reasons)
            ok = errors == 0 and jargon == 0
            criterion = "none" if ok else ("grounding" if errors else "clarity")
            return json.dumps(
                {
                    "verdict": "acceptable" if ok else "unacceptable",
                    "criterion": criterion,
                    "reason": "lexical checks",
                }
            )
        a, b = (_rule_rank(n, reasons) for n in notices[:2])
        if a != b:
            return json.dumps({"preferred": 1 if a < b else 2, "reason": "rank"})
        texts = [json.dumps(n, sort_keys=True) for n in notices[:2]]
        key = hashlib.sha256("".join(sorted(texts)).encode()).digest()[0] % 2
        chosen = min(texts) if key == 0 else max(texts)
        return json.dumps({"preferred": texts.index(chosen) + 1, "reason": "tie"})

    return respond
