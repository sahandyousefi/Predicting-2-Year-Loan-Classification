"""Latency and throughput benchmark of the scoring API and the batch scorer.

Three measurements, all on synthetic applicants:

- ``benchmark_api``: requests to ``/score`` and ``/score/batch`` through the
  FastAPI test client (in process, so request parsing, validation, scoring,
  explanation and serialization are timed but the network is not), or to a
  running server over HTTP with a given number of concurrent workers;
- ``benchmark_batch``: ``score_frame`` on frames of increasing size;
- ``profile_stages``: the share of batch time spent in validation, feature
  engineering, prediction and attribution.

Latencies are reported in milliseconds as mean and empirical quantiles over
timed calls after warm-up calls that are discarded. Throughput is rows scored
per second of wall-clock time. All figures depend on the hardware, the model
family and the size of the explanation background, and are only comparable
within one machine.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.data.schema import TARGET, validate_frame
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.explain.reason_codes import reason_codes
from credit_risk.explain.shap_explain import explain
from credit_risk.features.engineering import add_engineered_features
from credit_risk.models.persistence import ModelBundle
from credit_risk.serving.batch import score_frame

QUANTILES = (0.5, 0.9, 0.95, 0.99)


@dataclass(frozen=True)
class LatencySummary:
    """Summary of the latencies of ``n`` timed calls of ``rows`` rows each."""

    name: str
    rows: int
    n: int
    mean_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    rows_per_s: float

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def summarize(
    name: str, latencies_s: Sequence[float], rows: int, wall_s: float | None = None
) -> LatencySummary:
    """Latency quantiles in ms and throughput in rows per second.

    ``wall_s`` is the elapsed time of the whole run; it differs from the sum
    of latencies when calls overlap. Quantiles use linear interpolation, so
    p99 of fewer than 100 calls lies between the two largest values.
    """
    lat = np.asarray(latencies_s, dtype=float)
    if lat.size == 0:
        raise ValueError("no latencies to summarize")
    q = np.quantile(lat, QUANTILES) * 1000
    wall = float(lat.sum()) if wall_s is None else wall_s
    return LatencySummary(
        name=name,
        rows=rows,
        n=int(lat.size),
        mean_ms=float(lat.mean() * 1000),
        p50_ms=float(q[0]),
        p90_ms=float(q[1]),
        p95_ms=float(q[2]),
        p99_ms=float(q[3]),
        max_ms=float(lat.max() * 1000),
        rows_per_s=rows * lat.size / wall if wall > 0 else float("inf"),
    )


def time_calls(
    fn: Callable[[], object],
    n: int,
    warmup: int = 5,
    concurrency: int = 1,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[list[float], float]:
    """Latency of each of ``n`` calls of ``fn`` and the wall-clock total.

    With ``concurrency > 1`` calls are issued from a thread pool, so each
    latency includes time spent waiting for the server, which is what a
    client observes under load.
    """
    for _ in range(warmup):
        fn()

    def one(_: int) -> float:
        start = clock()
        fn()
        return clock() - start

    start = clock()
    if concurrency <= 1:
        latencies = [one(i) for i in range(n)]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            latencies = list(pool.map(one, range(n)))
    return latencies, clock() - start


def applicants(n: int, seed: int = 0) -> pd.DataFrame:
    """Synthetic applicant rows without the target."""
    return make_synthetic(SyntheticSpec(n=n, seed=seed)).drop(columns=[TARGET])


def request_payloads(raw: pd.DataFrame) -> list[dict[str, float | int]]:
    """JSON bodies of ``/score`` requests for raw applicant rows."""
    from credit_risk.serving.schemas import ATTRIBUTE_FIELDS, Applicant

    ints = {k for k, f in Applicant.model_fields.items() if f.annotation is int}
    return [
        {k: int(v) if k in ints else float(v) for k, v in row.items()}
        for row in raw[list(ATTRIBUTE_FIELDS)].to_dict("records")
    ]


@contextmanager
def in_process_client(bundle: ModelBundle) -> Iterator[Any]:
    """Test client of the scoring API without throttling and log output.

    Both would distort a timing run. The client is entered as a context, so
    that all requests share one event loop; otherwise each request starts its
    own and leaves objects behind, and calls become slower over a long run.
    """
    from fastapi.testclient import TestClient

    from credit_risk.serving.api import create_app
    from credit_risk.serving.limits import LimitConfig

    quiet = logging.getLogger("credit_risk.requests.benchmark")
    quiet.handlers = [logging.NullHandler()]
    quiet.propagate = False
    limits = LimitConfig(rate_per_second=0)
    with TestClient(create_app(bundle, logger=quiet, limits=limits)) as client:
        yield client


def benchmark_api(
    bundle: ModelBundle | None = None,
    n_requests: int = 200,
    batch_sizes: Sequence[int] = (10, 100),
    url: str | None = None,
    concurrency: int = 1,
    warmup: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Latency of single and batch scoring requests.

    Without ``url`` the app is built from ``bundle`` and called in process.
    With ``url`` requests go to a running server; ``concurrency`` applies
    only then, because the in-process client serializes calls.
    """
    import httpx

    context: AbstractContextManager[Any]
    if url is None:
        if bundle is None:
            raise ValueError("a bundle is needed without a url")
        context = in_process_client(bundle)
        concurrency = 1
    else:
        context = httpx.Client(base_url=url, timeout=30.0)

    payloads = request_payloads(applicants(max([1, *batch_sizes]) + n_requests, seed))
    counter = iter(range(10**9))
    rows = []
    with context as client:

        def single() -> None:
            body = payloads[next(counter) % len(payloads)]
            client.post("/score", json=body).raise_for_status()

        lat, wall = time_calls(single, n_requests, warmup, concurrency)
        rows.append(summarize("api /score", lat, 1, wall))
        n_batch = max(10, n_requests // 10)
        for size in batch_sizes:
            body = {"applicants": payloads[:size]}

            def batch(body: dict[str, Any] = body) -> None:
                client.post("/score/batch", json=body).raise_for_status()

            lat, wall = time_calls(batch, n_batch, min(warmup, 2), concurrency)
            rows.append(summarize("api /score/batch", lat, size, wall))
    return pd.DataFrame([r.to_dict() for r in rows])


def benchmark_batch(
    bundle: ModelBundle,
    sizes: Sequence[int] = (100, 1000, 10000),
    repeats: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Latency and throughput of ``score_frame`` by number of rows."""
    raw = applicants(max(sizes), seed)
    rows = []
    for size in sizes:
        frame = raw.iloc[:size]

        def run(frame: pd.DataFrame = frame) -> pd.DataFrame:
            return score_frame(bundle, frame)

        lat, wall = time_calls(run, repeats, 1)
        rows.append(summarize("batch score_frame", lat, size, wall).to_dict())
    return pd.DataFrame(rows)


def profile_stages(
    bundle: ModelBundle, n: int = 5000, repeats: int = 3, seed: int = 0
) -> pd.DataFrame:
    """Median time of each stage of batch scoring and its share of the total."""
    raw = applicants(n, seed)
    X = add_engineered_features(raw)[bundle.features]
    attribution = explain(bundle.model, X, bundle.background)
    stages: dict[str, Callable[[], object]] = {
        "validate": lambda: validate_frame(raw, require_target=False),
        "features": lambda: add_engineered_features(raw)[bundle.features],
        "predict": lambda: bundle.model.predict_proba(X),
        "attribution": lambda: explain(bundle.model, X, bundle.background),
        "reason_codes": lambda: reason_codes(attribution),
    }
    rows = []
    for stage, fn in stages.items():
        lat, _ = time_calls(fn, repeats, 1)
        rows.append({"stage": stage, "rows": n, "median_ms": np.median(lat) * 1000})
    out = pd.DataFrame(rows)
    out["share"] = out["median_ms"] / out["median_ms"].sum()
    return out
