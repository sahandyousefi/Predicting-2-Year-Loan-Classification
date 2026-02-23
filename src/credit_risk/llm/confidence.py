"""Verbalized confidence of field extraction against agreement-based confidence.

Two confidences can be attached to an extracted field. The model can state
one, as prompt ``application_extraction`` v3 asks it to, or the field can be
extracted :math:`K` times and its confidence taken as the share of runs that
agree with the consensus (:mod:`credit_risk.llm.selective`). Each is scored
against the correctness of the value it accompanies:

* reliability curve: accuracy against mean confidence in equal-width bins;
* expected calibration error,
  :math:`\\mathrm{ECE} = \\sum_b \\frac{n_b}{N}\\,|\\mathrm{acc}_b - \\mathrm{conf}_b|`;
* Brier score of the confidence as a forecast of correctness;
* AUROC of the confidence for separating correct from wrong values, which
  measures ranking and is unchanged by any monotone recalibration.

A value counts as wrong when it differs from the stated value or when the
field was not stated at all. Both confidences are also recalibrated by
isotonic regression on a calibration split, which repairs their level but
not their ranking.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from credit_risk.llm.client import MockLLM
from credit_risk.llm.extraction import FIELDS, extract_fields
from credit_risk.llm.extraction_baseline import (
    application_from_prompt,
    rule_based_extract,
)
from credit_risk.llm.selective import (
    Run,
    _matches,
    extract_with_agreement,
    noisy_rule_responder,
)

VERBAL_VERSION = 3


def reliability_table(
    confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    """Accuracy and mean confidence in equal-width bins on [0, 1].

    The last bin is closed, so a confidence of 1 falls in it. Empty bins are
    left out.
    """
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=float)
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            rows.append(
                {
                    "bin": f"[{b / n_bins:.1f}, {(b + 1) / n_bins:.1f}"
                    + ("]" if b == n_bins - 1 else ")"),
                    "n": int(mask.sum()),
                    "confidence": float(conf[mask].mean()),
                    "accuracy": float(ok[mask].mean()),
                }
            )
    return pd.DataFrame(rows)


def calibration_error(
    confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10
) -> float:
    """Expected calibration error over equal-width bins."""
    table = reliability_table(confidence, correct, n_bins)
    if table.empty:
        return float("nan")
    gap = (table["accuracy"] - table["confidence"]).abs()
    return float((table["n"] * gap).sum() / table["n"].sum())


def confidence_scores(
    confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10
) -> dict[str, float]:
    """Accuracy, mean confidence, ECE, Brier score and AUROC."""
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=float)
    both = 0 < ok.sum() < len(ok)
    return {
        "n": float(len(ok)),
        "accuracy": float(ok.mean()),
        "mean_confidence": float(conf.mean()),
        "ece": calibration_error(conf, ok, n_bins),
        "brier": float(np.mean((conf - ok) ** 2)),
        "auroc": float(roc_auc_score(ok, conf)) if both else float("nan"),
    }


def verbalizing_responder(
    error_rate: float,
    seed: int = 0,
    clean: tuple[float, float] = (18.0, 1.5),
    corrupted: tuple[float, float] = (12.0, 2.0),
) -> Callable[[str, str], str]:
    """Simulated extraction run that states a confidence for every value.

    Values come from :func:`noisy_rule_responder`. Confidence is drawn from a
    beta distribution with parameters ``clean`` for values the simulated run
    did not alter and ``corrupted`` for those it changed, then rounded to
    0.05 as stated probabilities usually are. The defaults put most mass
    above 0.8 with a weak signal, the pattern reported for verbalized
    confidence of instruction-tuned models; errors of the rule-based reader
    itself are not known to the run and receive the clean distribution. This
    is a simulation for offline tests, not a model of any provider.
    """
    noisy = noisy_rule_responder(error_rate, seed)

    def respond(system: str, user: str) -> str:
        out = json.loads(noisy(system, user))
        reference = rule_based_extract(application_from_prompt(user))["fields"]
        digest = hashlib.sha256(f"verbal|{seed}|{system}|{user}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        for name, item in out["fields"].items():
            if item["value"] is None:
                item["confidence"] = None
                continue
            a, b = clean if item == reference.get(name) else corrupted
            item["confidence"] = round(float(np.round(rng.beta(a, b) * 20) / 20), 2)
        return json.dumps(out)

    return respond


def confidence_table(
    texts: Sequence[str],
    gold: Sequence[dict[str, Any]],
    verbal_run: Run,
    agreement_runs: Sequence[Run],
) -> pd.DataFrame:
    """One row per answered field and method with confidence and correctness."""
    client, version = verbal_run
    rows = []
    for i, (text, truth) in enumerate(zip(texts, gold)):
        result = extract_fields(text, client, version=version)
        votes = extract_with_agreement(text, agreement_runs)
        for spec in FIELDS:
            t = truth.get(spec.name)
            candidates = (
                ("verbal", result.values.get(spec.name), result.confidence),
                ("agreement", votes[spec.name].value, None),
            )
            for method, value, stated in candidates:
                if value is None:
                    continue
                conf = (
                    votes[spec.name].confidence
                    if method == "agreement"
                    else (stated or {}).get(spec.name)
                )
                if conf is None:
                    continue
                rows.append(
                    {
                        "application": i,
                        "field": spec.name,
                        "method": method,
                        "stated": t is not None,
                        "confidence": float(conf),
                        "correct": t is not None and _matches(spec, value, t),
                    }
                )
    return pd.DataFrame(rows)


def compare_confidence(
    table: pd.DataFrame, calibration_share: float = 0.5, n_bins: int = 10
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Scores per method on the evaluation split, raw and recalibrated.

    The first ``calibration_share`` of applications fits, for each method,
    an isotonic map from confidence to accuracy; all scores are computed on
    the remaining applications.
    """
    cut = table["application"].quantile(calibration_share)
    cal, test = table[table["application"] <= cut], table[table["application"] > cut]
    rows, curves = [], {}
    for method in ("verbal", "agreement"):
        fit, part = cal[cal["method"] == method], test[test["method"] == method]
        if part.empty:
            continue
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(fit["confidence"], fit["correct"].astype(float))
        ok = part["correct"].to_numpy()
        raw = part["confidence"].to_numpy()
        for name, conf in ((method, raw), (f"{method}_isotonic", iso.predict(raw))):
            rows.append({"method": name, **confidence_scores(conf, ok, n_bins)})
            curves[name] = reliability_table(conf, ok, n_bins)
    return pd.DataFrame(rows), curves


def confidence_study(
    texts: Sequence[str],
    gold: Sequence[dict[str, Any]],
    error_rate: float = 0.1,
    runs: int = 5,
    calibration_share: float = 0.5,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Offline comparison with simulated runs.

    The verbal run uses prompt v3; the agreement runs alternate versions 1
    and 2 with independent simulated errors, as in the selective extraction
    study.
    """
    verbal: Run = (
        MockLLM(verbalizing_responder(error_rate, seed=seed + 100)),
        VERBAL_VERSION,
    )
    agreement: list[Run] = [
        (MockLLM(noisy_rule_responder(error_rate, seed=seed + i)), 1 + i % 2)
        for i in range(runs)
    ]
    table = confidence_table(texts, gold, verbal, agreement)
    return compare_confidence(table, calibration_share)
