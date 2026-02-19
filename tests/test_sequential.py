import numpy as np
import pytest

from credit_risk.cli import main
from credit_risk.monitoring.sequential import (
    calibration_z,
    cusum,
    ewma,
    monitor_batches,
    normal_stream,
    portfolio_stream,
    run_length_table,
    score_shift_z,
    simulate_run_lengths,
)


def test_cusum_never_alarms_on_zero():
    assert cusum(np.zeros(500)).alarm_at is None


def test_cusum_alarm_time_for_constant_shift():
    # S_t = 0.5 t exceeds h = 4 first at t = 9.
    assert cusum(np.ones(20), k=0.5, h=4.0).alarm_at == 9
    assert cusum(-np.ones(20), k=0.5, h=4.0).alarm_at == 9


def test_ewma_limits_converge():
    result = ewma(np.zeros(200), lam=0.2, L=3.0)
    assert result.limit[0] == pytest.approx(3.0 * 0.2)
    assert result.limit[-1] == pytest.approx(3.0 * np.sqrt(0.2 / 1.8))
    assert ewma(np.full(50, 2.0)).alarm_at is not None


def test_ewma_rejects_bad_lambda():
    with pytest.raises(ValueError):
        ewma(np.zeros(5), lam=0.0)


def test_run_lengths_match_reference_values():
    # Two-sided CUSUM with k = 0.5 and h = 4 has ARL0 of about 168 and an
    # ARL of about 8.4 for a one standard deviation shift.
    charts = {"cusum": lambda z: cusum(z, 0.5, 4.0)}
    (in_control,) = simulate_run_lengths(charts, normal_stream(2000), 300, seed=3)
    (shifted,) = simulate_run_lengths(charts, normal_stream(200, 1.0), 300, seed=3)
    assert 130 < in_control.mean < 210
    assert 7.0 < shifted.mean < 10.0
    assert shifted.alarmed_share == 1.0


def test_shift_after_change_point_is_detected_after_it():
    charts = {"cusum": lambda z: cusum(z, 0.5, 4.0)}
    stream = normal_stream(300, shift=2.0, change_at=100)
    (result,) = simulate_run_lengths(charts, stream, 100, seed=0)
    assert result.median > 100


def test_calibration_z_is_zero_when_counts_match():
    p = np.full(100, 0.1)
    y = np.zeros(100)
    y[:10] = 1
    assert calibration_z([p], [y])[0] == pytest.approx(0.0)


def test_score_shift_z_sign():
    rng = np.random.default_rng(0)
    ref = rng.uniform(0.02, 0.3, 5000)
    z = score_shift_z(ref, [ref[:200], np.minimum(ref[:200] * 1.5, 0.99)])
    assert z[1] > z[0]


@pytest.fixture(scope="module")
def pool():
    rng = np.random.default_rng(1)
    return 1 / (1 + np.exp(-rng.normal(-2.0, 1.0, 4000)))


def test_portfolio_stream_in_control_is_standard(pool):
    rng = np.random.default_rng(2)
    z = portfolio_stream(pool, pool, 400, 100)(rng)
    assert abs(z.mean()) < 0.2
    assert 0.8 < z.std() < 1.2
    zc = portfolio_stream(pool, pool, 400, 100, statistic="calibration")(rng)
    assert abs(zc.mean()) < 0.2
    assert 0.8 < zc.std() < 1.2


def test_portfolio_stream_shifts(pool):
    rng = np.random.default_rng(2)
    assert portfolio_stream(pool, pool, 100, 100, tilt=0.3)(rng).mean() > 1.0
    calib = portfolio_stream(
        pool, pool, 100, 100, odds_ratio=1.5, statistic="calibration"
    )(rng)
    assert calib.mean() > 1.0
    with pytest.raises(ValueError):
        portfolio_stream(pool, pool, 10, 10, statistic="psi")


def test_monitor_batches_table(pool):
    rng = np.random.default_rng(4)
    batches = [rng.choice(pool, 150) for _ in range(30)]
    outcomes = [
        rng.random(150) < b * (1.8 if i >= 10 else 1.0) for i, b in enumerate(batches)
    ]
    table = monitor_batches(pool, batches, outcomes)
    assert len(table) == 30
    for column in ["score_z", "calibration_z", "calibration_cusum_alarm"]:
        assert column in table
    assert table["calibration_cusum_alarm"].iloc[10:].any()


def test_run_length_table_detects_larger_shifts_faster(pool):
    table = run_length_table(
        pool,
        pool,
        batch_size=100,
        horizon=150,
        tilts=(0.0, 0.3),
        odds_ratios=(1.0, 1.5),
        n_sim=40,
        seed=0,
    )
    assert len(table) == 8
    cusum_rows = table[table["chart"] == "cusum"].set_index("scenario")
    assert cusum_rows.loc["tilt=0.3", "median"] < cusum_rows.loc["tilt=0", "median"]
    assert (
        cusum_rows.loc["odds_ratio=1.5", "median"]
        < cusum_rows.loc["odds_ratio=1", "median"]
    )


def test_cli_sequential(tmp_path):
    code = main(
        [
            "sequential",
            "--n",
            "2000",
            "--horizon",
            "60",
            "--n-sim",
            "10",
            "--batch-size",
            "50",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert (tmp_path / "run_lengths.csv").exists()
