import itertools

import numpy as np
import pytest

from credit_risk.serving.app_logic import demo_bundle
from credit_risk.serving.benchmark import (
    applicants,
    benchmark_batch,
    profile_stages,
    summarize,
    time_calls,
)


@pytest.fixture(scope="module")
def bundle():
    return demo_bundle(n=2000)


def test_summary_matches_numpy_quantiles():
    lat = np.random.default_rng(0).exponential(0.01, 500)
    s = summarize("x", lat, rows=10)
    assert s.p50_ms == pytest.approx(np.median(lat) * 1000)
    assert s.p99_ms == pytest.approx(np.quantile(lat, 0.99) * 1000)
    assert s.p50_ms <= s.p90_ms <= s.p95_ms <= s.p99_ms <= s.max_ms
    assert s.rows_per_s == pytest.approx(10 * 500 / lat.sum())
    assert summarize("x", lat, 10, wall_s=lat.sum() / 4).rows_per_s == pytest.approx(
        4 * s.rows_per_s
    )
    with pytest.raises(ValueError):
        summarize("x", [], 1)


def test_time_calls_discards_warmup_and_uses_the_clock():
    ticks = itertools.count(0.0, 0.5)
    calls = []
    lat, wall = time_calls(
        lambda: calls.append(1), 4, warmup=3, clock=lambda: next(ticks)
    )
    assert len(calls) == 7 and lat == [0.5] * 4
    assert wall == pytest.approx(4.5)


def test_concurrent_calls_overlap():
    import time

    lat, wall = time_calls(lambda: time.sleep(0.02), 8, warmup=0, concurrency=4)
    assert len(lat) == 8 and wall < sum(lat)


def test_batch_benchmark_and_stage_profile(bundle):
    table = benchmark_batch(bundle, sizes=(10, 200), repeats=2)
    assert table["rows"].tolist() == [10, 200] and (table["rows_per_s"] > 0).all()
    stages = profile_stages(bundle, n=300, repeats=1)
    assert set(stages["stage"]) == {
        "validate",
        "features",
        "predict",
        "attribution",
        "reason_codes",
    }
    assert stages["share"].sum() == pytest.approx(1.0)


def test_api_benchmark_in_process(bundle):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from credit_risk.serving.benchmark import benchmark_api

    table = benchmark_api(bundle, n_requests=12, batch_sizes=(5,), warmup=1)
    assert table["name"].tolist() == ["api /score", "api /score/batch"]
    assert table.loc[1, "rows"] == 5 and table.loc[0, "n"] == 12
    with pytest.raises(ValueError):
        benchmark_api(None)


def test_applicants_have_no_target():
    raw = applicants(20)
    assert len(raw) == 20 and "dlq_2yrs" not in raw.columns
