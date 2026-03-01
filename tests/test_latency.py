import importlib.util
import itertools
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from credit_risk.serving.app_logic import demo_bundle  # noqa: E402
from credit_risk.serving.benchmark import in_process_client  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("latency", ROOT / "scripts/latency.py")
assert _spec is not None and _spec.loader is not None
latency = importlib.util.module_from_spec(_spec)
sys.modules["latency"] = latency
_spec.loader.exec_module(latency)


def test_fastest_call_is_kept_and_calls_alternate():
    order = []
    # Start and end of the calls a, b, a, b.
    ticks = iter([0.0, 5.0, 10.0, 12.0, 20.0, 23.0, 30.0, 39.0])
    best = latency.fastest(
        {"a": lambda: order.append("a"), "b": lambda: order.append("b")},
        repeats=2,
        clock=lambda: next(ticks),
    )
    assert best == {"a": 3.0, "b": 2.0}
    assert "".join(order) == "ab" * 3  # one untimed call of each comes first


def test_a_slower_machine_does_not_change_relative_times():
    times = {"score": 0.02, latency.REFERENCE: 0.01}
    slower = {k: 3 * v for k, v in times.items()}
    assert latency.relative(times) == pytest.approx({"score": 2.0})
    assert latency.relative(slower) == pytest.approx(latency.relative(times))


@pytest.mark.parametrize(
    ("value", "verdict"),
    [
        (2.0, "ok"),
        (3.5, "ok"),
        (3.6, "over budget"),
        (1.0, "faster, update the baseline"),
    ],
)
def test_verdicts_around_the_tolerance(value, verdict):
    assert latency.TOLERANCE == 1.75
    assert latency.compare({"score": value}, {"score": 2.0})[0]["verdict"] == verdict


def test_a_new_path_needs_a_new_baseline():
    with pytest.raises(ValueError, match="paths differ from the baseline: explain"):
        latency.compare({"score": 1.0, "explain": 1.0}, {"score": 1.0})


def test_a_disturbed_run_is_repeated_and_a_slow_path_still_fails():
    disturbed = iter([{"score": 5.0}, {"score": 1.1}, {"score": 9.0}])
    rows = latency.check(lambda: next(disturbed), {"score": 1.0})
    assert rows[0]["verdict"] == "ok" and rows[0]["ratio"] == pytest.approx(1.1)
    assert next(disturbed) == {"score": 9.0}  # no third attempt was made

    calls = itertools.count()
    slow = latency.check(
        lambda: {"score": 2.0 + 0.1 * next(calls)}, {"score": 1.0}, attempts=3
    )
    assert slow[0]["verdict"] == "over budget" and slow[0]["ratio"] == 2.0
    assert next(calls) == 3


def test_baseline_covers_the_timed_paths():
    baseline = json.loads(latency.BASELINE.read_text())
    bundle = demo_bundle(n=500)
    with in_process_client(bundle) as client:
        paths = latency.scoring_paths(bundle, client)
        paths["POST /score"]()
        paths["batch, 1 row"]()
    assert set(paths) == set(baseline)
    assert all(v > 0 for v in baseline.values())
    latency.reference_workload()()
