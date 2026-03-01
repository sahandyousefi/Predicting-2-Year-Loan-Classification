"""Latency budget of the scoring path, checked against a stored baseline.

``python scripts/latency.py check`` times single and batch scoring and fails
when a path takes more than ``TOLERANCE`` times its baseline.
``python scripts/latency.py write`` stores the current figures as the new
baseline in ``scripts/latency_baseline.json``.

Two properties of shared CI machines make raw times unusable as a budget. The
machines differ in speed, so every time is divided by that of a fixed reference
workload measured in the same run. Other processes can only make a call slower,
so the minimum over repeated calls is used instead of the mean or the median;
calls of all paths and of the reference alternate, which exposes them to the
same conditions.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.models.persistence import ModelBundle
from credit_risk.serving.app_logic import demo_bundle
from credit_risk.serving.batch import score_frame
from credit_risk.serving.benchmark import (
    applicants,
    in_process_client,
    request_payloads,
)

BASELINE = Path(__file__).resolve().with_name("latency_baseline.json")
TOLERANCE = 1.75
ATTEMPTS = 3
REFERENCE = "reference"

Workload = Callable[[], object]


def reference_workload() -> Workload:
    """Return a fixed mix of interpreter, NumPy and pandas work.

    The mix resembles that of the scoring path, so that a machine that is
    slower for one is slower for the other by about the same factor.
    """
    values = np.random.default_rng(0).normal(size=(20_000, 10))
    frame = pd.DataFrame(values[:2000])

    def work() -> None:
        counts: dict[int, float] = {}
        for i in range(20_000):
            counts[i % 97] = counts.get(i % 97, 0.0) + i * 0.5
        np.argsort(-values, axis=1, kind="stable")
        np.exp(values).sum()
        for _ in range(5):
            (frame * 2).T.groupby(lambda c: c % 3).sum()

    return work


def scoring_paths(bundle: ModelBundle, client: Any) -> dict[str, Workload]:
    """Return the timed calls by name."""
    raw = applicants(10_000)
    bodies = request_payloads(raw.iloc[:100])

    def post(path: str, body: object) -> None:
        client.post(path, json=body).raise_for_status()

    return {
        "batch, 1 row": lambda: score_frame(bundle, raw.iloc[:1]),
        "batch, 1000 rows": lambda: score_frame(bundle, raw.iloc[:1000]),
        "batch, 10000 rows": lambda: score_frame(bundle, raw),
        "POST /score": lambda: post("/score", bodies[0]),
        "POST /score/batch, 100 rows": lambda: post(
            "/score/batch", {"applicants": bodies}
        ),
    }


def fastest(
    workloads: Mapping[str, Workload],
    repeats: int,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, float]:
    """Return the shortest time of each workload over alternating calls."""
    for work in workloads.values():
        work()
    best = dict.fromkeys(workloads, float("inf"))
    gc.collect()
    gc.disable()
    try:
        for _ in range(repeats):
            for name, work in workloads.items():
                start = clock()
                work()
                best[name] = min(best[name], clock() - start)
    finally:
        gc.enable()
    return best


def relative(times: Mapping[str, float]) -> dict[str, float]:
    """Divide the times by that of the reference workload."""
    return {k: v / times[REFERENCE] for k, v in times.items() if k != REFERENCE}


def compare(current: Mapping[str, float], baseline: Mapping[str, float]) -> list[dict]:
    """Return the ratio to the baseline and a verdict for each path."""
    if set(current) != set(baseline):
        changed = sorted(set(current) ^ set(baseline))
        raise ValueError(f"paths differ from the baseline: {', '.join(changed)}")
    rows = []
    for name, value in current.items():
        ratio = value / baseline[name]
        verdict = "ok"
        if ratio > TOLERANCE:
            verdict = "over budget"
        elif ratio < 1 / TOLERANCE:
            # A stale baseline would hide the loss of this improvement.
            verdict = "faster, update the baseline"
        rows.append({"path": name, "ratio": ratio, "verdict": verdict})
    return rows


def check(
    measure: Callable[[], Mapping[str, float]],
    baseline: Mapping[str, float],
    attempts: int = ATTEMPTS,
) -> list[dict]:
    """Compare with the baseline, measuring again while a path is over budget.

    Attempts are combined by the minimum of the relative times, so a slower
    implementation stays over budget and a short disturbance does not.
    """
    best: dict[str, float] = {}
    rows: list[dict] = []
    for _ in range(attempts):
        best = {k: min(v, best.get(k, v)) for k, v in measure().items()}
        rows = compare(best, baseline)
        if all(r["verdict"] != "over budget" for r in rows):
            break
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Run the script and return its exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("check", "write"))
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args(argv)

    def measure() -> dict[str, float]:
        times = fastest(workloads, args.repeats)
        for name, seconds in times.items():
            print(f"{name}: {seconds * 1000:.2f} ms")
        return relative(times)

    bundle = demo_bundle()
    with in_process_client(bundle) as client:
        workloads = scoring_paths(bundle, client)
        workloads[REFERENCE] = reference_workload()
        if args.command == "write":
            figures = {k: round(v, 3) for k, v in measure().items()}
            BASELINE.write_text(json.dumps(figures, indent=2) + "\n")
            print(f"wrote {BASELINE.name}")
            return 0
        rows = check(measure, json.loads(BASELINE.read_text()))
    for row in rows:
        print(f"{row['path']}: {row['ratio']:.2f} of the baseline, {row['verdict']}")
    return int(any(r["verdict"] == "over budget" for r in rows))


if __name__ == "__main__":
    sys.exit(main())
