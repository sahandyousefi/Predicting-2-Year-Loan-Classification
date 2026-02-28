import json

import numpy as np
import pytest
from scipy.stats import binom

from credit_risk.cli import main
from credit_risk.llm.client import MockLLM
from credit_risk.llm.prompt_report import (
    compare_until_decided,
    echo_notice_responder,
    mcnemar_exact,
)
from credit_risk.llm.prompt_tests import (
    SequentialComparison,
    cases_needed,
    critical_wins,
    log_evidence,
    mcnemar_power,
    run_sequential,
    sample_size_table,
    stopping_study,
)


@pytest.mark.parametrize("m", [0, 1, 5, 6, 17, 60])
def test_critical_wins_match_the_exact_test(m):
    k = int(critical_wins(m))
    for wins in range(m + 1):
        a = np.arange(m) < m - wins
        rejected = m > 0 and mcnemar_exact(a, ~a) <= 0.05
        assert rejected == (max(wins, m - wins) >= k)


def test_power_matches_simulation():
    rng = np.random.default_rng(0)
    n, gain, d = 120, 0.1, 0.2
    m = rng.binomial(n, d, 40_000)
    w = rng.binomial(m, (d + gain) / (2 * d))
    simulated = (np.maximum(w, m - w) >= critical_wins(m)).mean()
    assert mcnemar_power(n, gain, d) == pytest.approx(simulated, abs=0.01)
    assert mcnemar_power(n, 0.0, d) <= 0.05


def test_cases_needed_reach_the_target():
    n = cases_needed(0.1, 0.2)
    assert mcnemar_power(n, 0.1, 0.2) >= 0.8 > mcnemar_power(n - 1, 0.1, 0.2)
    assert cases_needed(0.1, 0.1) < n
    with pytest.raises(ValueError, match="exceed"):
        cases_needed(0.2, 0.1)
    with pytest.raises(ValueError, match="zero"):
        cases_needed(0.0, 0.1)


def test_evidence_has_mean_one_under_equal_rates():
    for m in (1, 10, 50):
        w = np.arange(m + 1)
        expected = binom.pmf(w, m, 0.5) @ np.exp(log_evidence(w, m - w))
        assert expected == pytest.approx(1.0)


def test_comparison_accumulates_discordant_cases_only():
    state = SequentialComparison()
    state.update([True, True, False, False], [True, False, True, False])
    assert (state.cases, state.wins, state.losses) == (4, 1, 1)
    assert state.p_value == 1.0 and state.verdict == "no difference shown"
    assert state.update([False] * 15, [True] * 15)
    assert state.verdict == "new version better"
    # The p-value is that of the strongest evidence so far and cannot recover.
    p = state.p_value
    state.update([True] * 10, [False] * 10)
    assert state.p_value == p
    with pytest.raises(ValueError, match="paired"):
        state.update([True], [True, False])


def test_run_stops_at_the_first_decisive_batch():
    seen = []

    def evaluate(version, rows):
        seen.append((version, rows.start))
        return [version == 2] * (rows.stop - rows.start)

    state = run_sequential(evaluate, (1, 2), 100, batch=15)
    assert state.cases == 15 and seen == [(1, 0), (2, 0)]
    even = run_sequential(lambda v, r: [True] * (r.stop - r.start), (1, 2), 25, 10)
    assert even.cases == 25 and not even.decided


def test_repeated_testing_inflates_errors_and_the_sequential_rule_does_not():
    table = stopping_study(gains=(0.0, 0.1), n_cases=600, repeats=2000)
    null = table[table["gain"] == 0].set_index("rule")["rejected"]
    assert null["fixed"] <= 0.06
    assert null["sequential"] <= 0.05
    assert null["repeated"] > 0.12
    gain = table[table["gain"] == 0.1].set_index("rule")
    assert gain.loc["sequential", "rejected"] > 0.95
    assert gain.loc["sequential", "mean_cases"] < 300


def test_sample_size_table_leaves_impossible_gains_empty():
    table = sample_size_table(gains=(0.05, 0.1), discordances=(0.05, 0.2))
    assert np.isnan(table.loc[1, "discordance_0.05"])
    assert table.loc[0, "discordance_0.2"] > table.loc[1, "discordance_0.2"]


def test_prompt_versions_stop_early_and_save_calls():
    def responder(system, user):
        reply = json.loads(echo_notice_responder(system, user))
        if "25 words" not in system:
            reply["reasons"].append({"code": "EMPLOYMENT", "statement": "Job."})
        return json.dumps(reply)

    from credit_risk.llm.evaluation import load_notice_cases

    cases = load_notice_cases() * 10
    result = compare_until_decided(
        "notices", MockLLM(responder), (1, 2), cases=cases, batch=5
    )
    assert result.verdict == "new version better"
    assert result.cases < len(cases) / 2


def test_sequential_report_on_the_command_line(capsys):
    args = ["prompt-report", "--task", "notices", "--sequential"]
    assert main([*args, "--versions", "1", "2"]) == 0
    assert "no difference shown" in capsys.readouterr().out
    assert main([*args, "--versions", "1"]) == 2
