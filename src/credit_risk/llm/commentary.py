"""Monitoring commentary drafted from tables, with every number verified.

A monitoring report is read for its commentary, and a wrong number in the
commentary is worse than no commentary. The model therefore writes sentences
that cite table cells by identifier, and a deterministic check accepts a
draft only if

* every cited identifier exists,
* every number in a sentence equals one of the cells that sentence cites,
  allowing only for the rounding implied by the digits written, and
* every alert is named in at least one sentence.

A draft that fails after a retry is replaced by a template commentary built
from the same cells, so the report never carries an unverified number.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.llm.client import BudgetExceeded, LLMClient
from credit_risk.llm.notices import parse_json
from credit_risk.llm.prompts import load_prompt

NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?")
PSI_MODERATE = 0.1
PSI_SIGNIFICANT = 0.25
METRIC_NAMES = {
    "mean_pd": "mean PD",
    "default_rate": "default rate",
    "roc_auc": "ROC-AUC",
}


@dataclass
class CommentaryResult:
    sentences: list[dict[str, Any]]
    valid: bool
    errors: list[str] = field(default_factory=list)
    fallback_used: bool = False
    attempts: int = 0
    prompt_fingerprint: str = ""

    @property
    def text(self) -> str:
        return " ".join(s["text"] for s in self.sentences)


def facts_from_tables(tables: Mapping[str, pd.DataFrame]) -> dict[str, float]:
    """Numeric cells keyed as ``<table>.<row>.<column>``.

    The first column of each table names the rows.
    """
    facts = {}
    for name, table in tables.items():
        key = table.columns[0]
        for _, row in table.iterrows():
            for column in table.columns[1:]:
                value = row[column]
                if isinstance(value, (int, float, np.number)) and np.isfinite(value):
                    facts[f"{name}.{row[key]}.{column}"] = float(value)
    return facts


def _fmt(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:,.0f}"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.4f}".rstrip("0").rstrip(".")


def render_tables(tables: Mapping[str, pd.DataFrame]) -> str:
    """Markdown tables in which every numeric cell shows its identifier."""
    blocks = []
    for name, table in tables.items():
        key = table.columns[0]
        lines = [f"Table {name}", "| " + " | ".join(map(str, table.columns)) + " |"]
        lines.append("|" + "---|" * len(table.columns))
        for _, row in table.iterrows():
            cells = [str(row[key])]
            for column in table.columns[1:]:
                value = row[column]
                if isinstance(value, (int, float, np.number)) and np.isfinite(value):
                    cells.append(f"{_fmt(float(value))} [{name}.{row[key]}.{column}]")
                else:
                    cells.append(str(value))
            lines.append("| " + " | ".join(cells) + " |")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def numbers_in(text: str) -> list[tuple[str, float, int, bool]]:
    """Numbers written in ``text`` with their decimals and percent flag.

    Digits inside identifiers such as ``late_30_59`` are not numbers.
    """
    out = []
    for match in NUMBER.finditer(text):
        token = match.group(0)
        percent = token.endswith("%")
        digits = token.rstrip("%").replace(",", "")
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        out.append((token, float(digits), decimals, percent))
    return out


def number_matches(
    value: float, decimals: int, percent: bool, candidates: Sequence[float]
) -> bool:
    """Whether a written number is one of ``candidates`` rounded as written."""
    tol = 0.5 * 10.0**-decimals + 1e-9
    scale = 100.0 if percent else 1.0
    return any(abs(value - scale * c) <= tol for c in candidates)


def check_commentary(
    commentary: dict[str, Any], facts: Mapping[str, float], alerts: Sequence[str] = ()
) -> list[str]:
    """Problems with a draft; an empty list means it can be published."""
    sentences = commentary.get("sentences")
    if not isinstance(sentences, list) or not sentences:
        return ["'sentences' must be a non-empty list"]
    errors = []
    for i, sentence in enumerate(sentences, 1):
        if not isinstance(sentence, dict) or "text" not in sentence:
            errors.append(f"sentence {i} has no text")
            continue
        sources = sentence.get("sources") or []
        unknown = [s for s in sources if s not in facts]
        if unknown:
            errors.append(f"sentence {i} cites unknown cells {unknown}")
        cited = [facts[s] for s in sources if s in facts]
        for token, value, decimals, percent in numbers_in(str(sentence["text"])):
            if not number_matches(value, decimals, percent, cited):
                errors.append(f"sentence {i}: '{token}' is not in its cited cells")
    text = " ".join(str(s.get("text", "")) for s in sentences if isinstance(s, dict))
    for alert in alerts:
        if alert not in text:
            errors.append(f"alert '{alert}' is not discussed")
    return errors


def monitoring_tables(
    drift: pd.DataFrame, performance: pd.DataFrame | None = None
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Tables for the prompt and the inputs that must be discussed.

    Parameters
    ----------
    drift : DataFrame
        Output of :func:`credit_risk.monitoring.drift.drift_report`, with a
        row named ``score`` for the model output if available.
    performance : DataFrame, optional
        One row per metric with ``reference`` and ``current`` columns.
    """
    cols = ["feature", "psi", "reference_mean", "current_mean"]
    table = drift[cols].sort_values("psi", ascending=False, ignore_index=True)
    inputs = table[table["feature"] != "score"]
    summary = pd.DataFrame(
        {
            "item": ["inputs", "moderate", "significant"],
            "count": [
                len(inputs),
                int(
                    (
                        (inputs["psi"] >= PSI_MODERATE)
                        & (inputs["psi"] < PSI_SIGNIFICANT)
                    ).sum()
                ),
                int((inputs["psi"] >= PSI_SIGNIFICANT).sum()),
            ],
            "psi_threshold": [np.nan, PSI_MODERATE, PSI_SIGNIFICANT],
        }
    )
    tables = {"summary": summary, "drift": table}
    if performance is not None:
        tables["performance"] = performance.reset_index(drop=True)
    alerts = table.loc[table["psi"] >= PSI_SIGNIFICANT, "feature"].tolist()
    return tables, alerts


def performance_table(
    y_ref: Sequence[int] | None,
    pd_ref: Sequence[float],
    y_cur: Sequence[int] | None,
    pd_cur: Sequence[float],
) -> pd.DataFrame:
    """Mean PD, default rate and ROC-AUC for the reference and current samples.

    Outcome-based rows are NaN for a sample without outcomes, which is the
    usual case for recent applications.
    """
    from sklearn.metrics import roc_auc_score

    def stats(y: Sequence[int] | None, p: Sequence[float]) -> list[float]:
        prob = np.asarray(p, dtype=float)
        if y is None:
            return [float(prob.mean()), np.nan, np.nan]
        outcome = np.asarray(y, dtype=int)
        return [
            float(prob.mean()),
            float(outcome.mean()),
            float(roc_auc_score(outcome, prob)),
        ]

    return pd.DataFrame(
        {
            "metric": ["mean_pd", "default_rate", "roc_auc"],
            "reference": stats(y_ref, pd_ref),
            "current": stats(y_cur, pd_cur),
        }
    )


def template_commentary(tables: Mapping[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Deterministic commentary that cites every number it uses."""
    summary = tables["summary"].set_index("item")
    drift = tables["drift"]
    n, n_mod, n_sig = (int(summary.loc[k, "count"]) for k in summary.index)
    sentences = [
        {
            "text": f"Inputs with a significant shift (PSI of {PSI_SIGNIFICANT} or "
            f"more): {n_sig} of {n}; with a moderate shift (PSI from {PSI_MODERATE} "
            f"up to that level): {n_mod}.",
            "sources": [
                "summary.inputs.count",
                "summary.significant.count",
                "summary.significant.psi_threshold",
                "summary.moderate.count",
                "summary.moderate.psi_threshold",
            ],
        }
    ]
    shifted = drift[(drift["psi"] >= PSI_MODERATE) & (drift["feature"] != "score")]
    for row in shifted.itertuples(index=False):
        ids = [
            f"drift.{row.feature}.{c}"
            for c in ("psi", "reference_mean", "current_mean")
        ]
        sentences.append(
            {
                "text": f"{row.feature} has a PSI of {row.psi:.3f}, with a mean of "
                f"{_fmt(row.current_mean)} against {_fmt(row.reference_mean)} in the "
                "reference sample.",
                "sources": ids,
            }
        )
    score = drift[drift["feature"] == "score"]
    if len(score):
        sentences.append(
            {
                "text": f"The PSI of the score is {score['psi'].iloc[0]:.3f}.",
                "sources": ["drift.score.psi"],
            }
        )
    if "performance" in tables:
        for row in tables["performance"].itertuples(index=False):
            if not (np.isfinite(row.reference) and np.isfinite(row.current)):
                continue
            ids = [f"performance.{row.metric}.{c}" for c in ("current", "reference")]
            sentences.append(
                {
                    "text": f"The {METRIC_NAMES.get(row.metric, row.metric)} is "
                    f"{row.current:.3f} against {row.reference:.3f} in the "
                    "reference sample.",
                    "sources": ids,
                }
            )
    if len(sentences) == 1:
        sentences.append(
            {"text": "No input or score shift calls for review.", "sources": []}
        )
    return sentences


def draft_commentary(
    tables: Mapping[str, pd.DataFrame],
    alerts: Sequence[str],
    client: LLMClient | None = None,
    max_attempts: int = 2,
    version: int | None = None,
) -> CommentaryResult:
    """Draft commentary with the LLM and publish it only if it verifies.

    Without a client the template commentary is returned. It is checked by
    the same rules, so a defect in the template would also be caught.
    """
    facts = facts_from_tables(tables)
    prompt = load_prompt("monitoring_commentary", version)
    errors: list[str] = []
    attempt = 0
    if client is not None:
        system, user = prompt.render(
            alerts=", ".join(alerts) or "none", tables=render_tables(tables)
        )
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.complete(system, user, json_mode=True)
            except BudgetExceeded as exc:
                errors = [f"budget exceeded: {exc}"]
                break
            try:
                draft = parse_json(response.text)
            except (json.JSONDecodeError, ValueError) as exc:
                errors = [f"invalid JSON: {exc}"]
                continue
            errors = check_commentary(draft, facts, alerts)
            if not errors:
                return CommentaryResult(
                    draft["sentences"], True, [], False, attempt, prompt.fingerprint
                )
    sentences = template_commentary(tables)
    template_errors = check_commentary({"sentences": sentences}, facts, alerts)
    if template_errors:
        raise RuntimeError(f"template commentary failed its check: {template_errors}")
    return CommentaryResult(
        sentences,
        client is None,
        errors,
        client is not None,
        attempt,
        prompt.fingerprint,
    )
