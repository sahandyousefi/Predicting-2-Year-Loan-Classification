"""Model card sections drafted from run artifacts, sentence by sentence.

The tables of a training run (``metrics.json``) are split into the sections
of a model card. For each section the LLM writes sentences that cite table
cells by identifier, as in :mod:`credit_risk.llm.commentary`. Each sentence
is then checked on its own and is kept only if

* it cites at least one cell, and every cited cell exists;
* every number it writes equals one of its cited cells, up to the rounding
  implied by the digits written; and
* a statement about the direction of an input's effect cites exactly one
  coefficient whose sign agrees with it.

Sentences that fail are removed with the reason, rather than rejecting the
whole draft, because one wrong sentence should not discard several correct
ones. A section left without any verified sentence falls back to a template
built from the same cells and checked by the same rules. The card records,
for every section, whether its text came from the model or the template and
which sentences were removed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from credit_risk.llm.client import BudgetExceeded, LLMClient
from credit_risk.llm.commentary import (
    facts_from_tables,
    number_matches,
    numbers_in,
    render_tables,
)
from credit_risk.llm.notices import parse_json
from credit_risk.llm.prompts import load_prompt

INCREASE = re.compile(
    r"\b(raises?|raising|increases?|increasing|higher risk|more likely)\b", re.I
)
DECREASE = re.compile(
    r"\b(lowers?|lowering|reduces?|reducing|decreases?|decreasing|lower risk|"
    r"less likely)\b",
    re.I,
)

SECTIONS: dict[str, tuple[str, str]] = {
    "performance": (
        "Performance",
        "Discrimination and calibration on the test sample with bootstrap "
        "intervals, and the cross-validated AUC on the training sample.",
    ),
    "decision": (
        "Decision threshold",
        "Classification metrics at the default and the tuned threshold.",
    ),
    "drivers": (
        "Main drivers",
        "The inputs with the largest standardized coefficients and the "
        "direction of their effect on the probability of default.",
    ),
}
METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "gini": "Gini",
    "ks": "KS",
    "pr_auc": "PR-AUC",
    "brier": "Brier score",
    "ece": "ECE",
}


def card_tables(
    metrics: Mapping[str, Any], top_k: int = 5, coverage: float = 0.95
) -> dict[str, dict[str, pd.DataFrame]]:
    """Tables of each section from the ``metrics.json`` of a training run."""
    test = pd.DataFrame(
        [
            {"metric": name, **values, "coverage": coverage}
            for name, values in metrics["test_intervals"].items()
        ]
    )
    cv = pd.DataFrame(
        [
            {
                "metric": "roc_auc",
                "mean": metrics["cv_roc_auc_mean"],
                "std": metrics["cv_roc_auc_std"],
            }
        ]
    )
    keys = ("threshold", "accuracy", "precision", "recall", "f1")
    thresholds = pd.DataFrame(
        [
            {"rule": rule, **{k: metrics[key][k] for k in keys}}
            for rule, key in (
                ("default", "test_default_threshold"),
                ("tuned", "test_tuned_threshold"),
            )
        ]
    )
    coefs = pd.Series(metrics["coefficients"], dtype=float)
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index[:top_k])
    drivers = pd.DataFrame({"feature": top.index, "coefficient": top.to_numpy()})
    return {
        "performance": {"test": test, "cv": cv},
        "decision": {"thresholds": thresholds},
        "drivers": {"coefficients": drivers},
    }


def _direction_error(text: str, sources: list[str], facts: Mapping[str, float]):
    up, down = bool(INCREASE.search(text)), bool(DECREASE.search(text))
    if not (up or down):
        return None
    coefs = [s for s in sources if s.startswith("coefficients.")]
    if len(coefs) != 1 or up == down:
        return "states a direction that cannot be tied to one coefficient"
    sign = facts[coefs[0]]
    if (up and sign <= 0) or (down and sign >= 0):
        return f"direction contradicts {coefs[0]}"
    return None


def check_sentence(sentence: Any, facts: Mapping[str, float]) -> str | None:
    """Reason to remove a sentence, or ``None`` if it verifies."""
    if not isinstance(sentence, dict) or not str(sentence.get("text", "")).strip():
        return "no text"
    text = str(sentence["text"])
    sources = sentence.get("sources") or []
    if not isinstance(sources, list) or not sources:
        return "cites no cell"
    unknown = [s for s in sources if s not in facts]
    if unknown:
        return f"cites unknown cells {unknown}"
    cited = [facts[s] for s in sources]
    for token, value, decimals, percent in numbers_in(text):
        if not number_matches(value, decimals, percent, cited):
            return f"'{token}' is not in its cited cells"
    return _direction_error(text, sources, facts)


def template_section(name: str, tables: Mapping[str, pd.DataFrame]) -> list[dict]:
    """Deterministic sentences for a section, each citing its cells."""
    out = []
    if name == "performance":
        test = tables["test"].set_index("metric")
        for metric in ("roc_auc", "ks", "brier", "ece"):
            if metric not in test.index:
                continue
            r = test.loc[metric]
            ids = [f"test.{metric}.{c}" for c in ("estimate", "ci_low", "ci_high")]
            out.append(
                {
                    "text": f"The test {METRIC_LABELS[metric]} is {r.estimate:.4f} "
                    f"(bootstrap interval {r.ci_low:.4f} to {r.ci_high:.4f}).",
                    "sources": ids,
                }
            )
        cv = tables["cv"].iloc[0]
        out.append(
            {
                "text": f"The cross-validated ROC-AUC on the training sample is "
                f"{cv['mean']:.4f} with a standard deviation of {cv['std']:.4f}.",
                "sources": ["cv.roc_auc.mean", "cv.roc_auc.std"],
            }
        )
    elif name == "decision":
        for r in tables["thresholds"].itertuples(index=False):
            ids = [f"thresholds.{r.rule}.{c}" for c in ("threshold", "precision")]
            ids.append(f"thresholds.{r.rule}.recall")
            out.append(
                {
                    "text": f"At the {r.rule} threshold of {r.threshold:.4f}, "
                    f"precision is {r.precision:.4f} and recall is {r.recall:.4f}.",
                    "sources": ids,
                }
            )
    elif name == "drivers":
        for r in tables["coefficients"].itertuples(index=False):
            verb = "raises" if r.coefficient > 0 else "lowers"
            out.append(
                {
                    "text": f"A higher {r.feature} {verb} the PD, with a "
                    f"standardized coefficient of {r.coefficient:.4f}.",
                    "sources": [f"coefficients.{r.feature}.coefficient"],
                }
            )
    else:
        raise KeyError(f"unknown section '{name}'")
    return out


@dataclass
class SectionDraft:
    name: str
    title: str
    sentences: list[dict[str, Any]]
    source: str
    removed: list[tuple[str, str]] = field(default_factory=list)
    attempts: int = 0

    @property
    def text(self) -> str:
        return " ".join(s["text"] for s in self.sentences)


@dataclass
class ModelCardDraft:
    sections: list[SectionDraft]
    prompt_fingerprint: str
    run: Mapping[str, Any]

    def to_markdown(self) -> str:
        lines = ["# Model card draft", ""]
        for s in self.sections:
            lines += [f"## {s.title}", "", s.text, ""]
        lines += ["## Provenance", ""]
        lines.append("| Section | Text from | Sentences kept | Sentences removed |")
        lines.append("| --- | --- | --- | --- |")
        for s in self.sections:
            lines.append(
                f"| {s.title} | {s.source} | {len(s.sentences)} | {len(s.removed)} |"
            )
        lines.append("")
        run = ", ".join(f"{k} {v}" for k, v in self.run.items())
        lines.append(f"Run: {run}. Prompt fingerprint: {self.prompt_fingerprint}.")
        return "\n".join(lines) + "\n"


def draft_section(
    name: str,
    tables: Mapping[str, pd.DataFrame],
    client: LLMClient | None = None,
    max_attempts: int = 2,
    version: int | None = None,
) -> SectionDraft:
    """Draft one section and keep only the sentences that verify."""
    title, guidance = SECTIONS[name]
    facts = facts_from_tables(tables)
    removed: list[tuple[str, str]] = []
    attempt = 0
    if client is not None:
        prompt = load_prompt("model_card_section", version)
        system, user = prompt.render(
            section=title, guidance=guidance, tables=render_tables(tables)
        )
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.complete(system, user, json_mode=True)
            except BudgetExceeded as exc:
                removed.append(("", f"budget exceeded: {exc}"))
                break
            try:
                draft = parse_json(response.text)
            except (json.JSONDecodeError, ValueError) as exc:
                removed.append(("", f"invalid JSON: {exc}"))
                continue
            kept = []
            for sentence in draft.get("sentences") or []:
                reason = check_sentence(sentence, facts)
                if reason is None:
                    kept.append(
                        {"text": sentence["text"], "sources": sentence["sources"]}
                    )
                else:
                    text = (
                        sentence.get("text", "") if isinstance(sentence, dict) else ""
                    )
                    removed.append((str(text), reason))
            if kept:
                return SectionDraft(name, title, kept, "model", removed, attempt)
    sentences = template_section(name, tables)
    errors = [r for s in sentences if (r := check_sentence(s, facts))]
    if errors:
        raise RuntimeError(f"template section '{name}' failed its check: {errors}")
    return SectionDraft(name, title, sentences, "template", removed, attempt)


def draft_model_card(
    metrics: Mapping[str, Any],
    client: LLMClient | None = None,
    top_k: int = 5,
    version: int | None = None,
) -> ModelCardDraft:
    """Draft every section of the model card from a run's metrics."""
    tables = card_tables(metrics, top_k=top_k)
    sections = [
        draft_section(name, tables[name], client, version=version) for name in SECTIONS
    ]
    fp = metrics.get("fingerprint", {})
    run = {k: fp[k] for k in ("data_hash", "config_hash", "git_commit") if k in fp}
    return ModelCardDraft(
        sections, load_prompt("model_card_section", version).fingerprint, run
    )


def evaluate_sentence_check(path: str | None = None) -> pd.DataFrame:
    """Accuracy of :func:`check_sentence` on the labeled sentence set.

    Returns one row per category with the number of cases and the number on
    which the check agreed with the label.
    """
    from pathlib import Path

    import yaml

    source = Path(path) if path else Path(__file__).parent / "eval"
    if source.is_dir():
        source = source / "model_card_sentences.yaml"
    spec = yaml.safe_load(source.read_text())
    facts = {k: float(v) for k, v in spec["facts"].items()}
    rows = []
    for case in spec["cases"]:
        sentence = {"text": case["text"], "sources": case["sources"]}
        kept = check_sentence(sentence, facts) is None
        rows.append(
            {
                "category": case["category"],
                "id": case["id"],
                "correct": kept == bool(case["keep"]),
            }
        )
    cases = pd.DataFrame(rows)
    return (
        cases.groupby("category", sort=False)["correct"]
        .agg(cases="size", correct="sum")
        .reset_index()
    )
