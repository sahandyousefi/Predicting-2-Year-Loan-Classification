"""Shadow scoring of a challenger bundle inside the scoring service.

The champion decides; the challenger is scored on the same request after the
response has been sent, and its result is written to a JSON Lines log next to
the champion's. Nothing the challenger produces is returned, and a failure of
the challenger is logged and never reaches the client. Each record holds the
request id, the two bundle ids, the PDs and the decisions, and no applicant
attributes, so the log can be kept and shared under the retention rules of
operational data rather than those of application data.

The disagreement report summarizes a log before any outcomes are known: the
decision agreement rate and Cohen's kappa, the swap set (applicants the
challenger would decline that the champion approves, and the reverse), the
approval rates of both, the rank correlation of the PDs and the distribution
of the PD differences. A champion-challenger test on outcomes
(:mod:`credit_risk.monitoring.champion_challenger`) follows once the swap set
has matured.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from credit_risk.features.engineering import add_engineered_features
from credit_risk.models.persistence import ModelBundle, load_bundle

SHADOW_FIELDS = (
    "request_id",
    "timestamp",
    "champion_id",
    "challenger_id",
    "champion_pd",
    "challenger_pd",
    "champion_decision",
    "challenger_decision",
    "error",
)


def decide(pd_hat: np.ndarray, threshold: float) -> list[str]:
    return ["approve" if p < threshold else "decline" for p in pd_hat]


@dataclass
class ShadowScorer:
    """Scores a challenger bundle and appends the comparison to ``log_path``."""

    bundle: ModelBundle
    log_path: Path
    bundle_id: str | None = None

    def __post_init__(self) -> None:
        self.log_path = Path(self.log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _write(self, records: list[dict[str, Any]]) -> None:
        lines = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
        with self._lock, self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(lines)

    def record(
        self,
        request_ids: Sequence[str],
        raw: pd.DataFrame,
        champion_pd: Sequence[float],
        champion_decision: Sequence[str],
        champion_id: str | None,
    ) -> None:
        """Score the challenger on ``raw`` and log it next to the champion.

        Any exception from the challenger is caught and logged with the
        champion's result, so the shadow path cannot fail a request.
        """
        now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        error = None
        challenger_decision: Sequence[str | None]
        try:
            X = add_engineered_features(raw)[self.bundle.features]
            challenger_pd = self.bundle.model.predict_proba(X)[:, 1]
            challenger_decision = decide(challenger_pd, self.bundle.threshold)
        except Exception as exc:  # noqa: BLE001 - the shadow path must not raise
            error = f"{type(exc).__name__}: {exc}"[:200]
            challenger_pd = np.full(len(raw), np.nan)
            challenger_decision = [None] * len(raw)
        records = [
            {
                "request_id": rid,
                "timestamp": now,
                "champion_id": champion_id,
                "challenger_id": self.bundle_id,
                "champion_pd": round(float(cp), 6),
                "challenger_pd": None if np.isnan(sp) else round(float(sp), 6),
                "champion_decision": cd,
                "challenger_decision": sd,
                "error": error,
            }
            for rid, cp, cd, sp, sd in zip(
                request_ids,
                champion_pd,
                champion_decision,
                challenger_pd,
                challenger_decision,
            )
        ]
        self._write(records)


def shadow_from_environment() -> ShadowScorer | None:
    """Challenger configured by environment variables, if any.

    ``CREDIT_RISK_SHADOW_MODEL`` names a bundle file. With
    ``CREDIT_RISK_REGISTRY`` set, ``CREDIT_RISK_SHADOW_STAGE`` (usually
    ``staging``) selects the latest bundle in that stage instead. The log goes
    to ``CREDIT_RISK_SHADOW_LOG`` (default ``artifacts/shadow.jsonl``).
    """
    log = Path(os.environ.get("CREDIT_RISK_SHADOW_LOG", "artifacts/shadow.jsonl"))
    stage = os.environ.get("CREDIT_RISK_SHADOW_STAGE")
    root = os.environ.get("CREDIT_RISK_REGISTRY")
    if stage and root:
        from credit_risk.models.bundle_registry import BundleRegistry

        bundle_id, bundle = BundleRegistry(root).load(stage=stage)
        return ShadowScorer(bundle, log, bundle_id)
    path = os.environ.get("CREDIT_RISK_SHADOW_MODEL")
    if path:
        return ShadowScorer(load_bundle(path), log, Path(path).name)
    return None


def read_shadow_log(path: str | Path) -> pd.DataFrame:
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return pd.DataFrame(rows, columns=list(SHADOW_FIELDS))


def _kappa(a: np.ndarray, b: np.ndarray) -> float:
    p_o = float((a == b).mean())
    p_e = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return 1.0 if p_e == 1 else (p_o - p_e) / (1 - p_e)


def disagreement_report(log: pd.DataFrame) -> dict[str, float]:
    """Agreement between champion and challenger over a shadow log.

    Records with a challenger error are counted and excluded from the other
    statistics.
    """
    ok = log[log["error"].isna() & log["challenger_pd"].notna()]
    out: dict[str, float] = {
        "n_requests": int(len(log)),
        "n_errors": int(len(log) - len(ok)),
    }
    if ok.empty:
        return out
    champ = (ok["champion_decision"] == "approve").to_numpy()
    chall = (ok["challenger_decision"] == "approve").to_numpy()
    diff = ok["challenger_pd"].to_numpy(float) - ok["champion_pd"].to_numpy(float)
    rho = (
        float(spearmanr(ok["champion_pd"], ok["challenger_pd"])[0])
        if ok["champion_pd"].nunique() > 1 and ok["challenger_pd"].nunique() > 1
        else float("nan")
    )
    out.update(
        {
            "agreement": float((champ == chall).mean()),
            "kappa": _kappa(champ, chall),
            "champion_approval_rate": float(champ.mean()),
            "challenger_approval_rate": float(chall.mean()),
            "swap_in": int((~champ & chall).sum()),
            "swap_out": int((champ & ~chall).sum()),
            "spearman_pd": rho,
            "mean_pd_difference": float(diff.mean()),
            "mean_abs_pd_difference": float(np.abs(diff).mean()),
            "p95_abs_pd_difference": float(np.quantile(np.abs(diff), 0.95)),
        }
    )
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}
