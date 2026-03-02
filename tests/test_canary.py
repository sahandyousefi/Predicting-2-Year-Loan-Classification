import json

import numpy as np
import pytest
from scipy.stats import binom

from credit_risk.cli import main
from credit_risk.llm.canary import (
    EVENTS,
    CanaryLog,
    ChangeDetector,
    ask,
    build_canaries,
    detection_study,
    offline_client,
    offline_responder,
    rate_limit,
    record_reference,
    replay,
    replay_evidence,
    set_fingerprint,
)
from credit_risk.llm.client import MockLLM


@pytest.fixture(scope="module")
def canaries():
    return build_canaries(per_task=5)


@pytest.fixture(scope="module")
def reference(canaries):
    return record_reference(offline_client(), canaries, runs=4)


def fresh(log: CanaryLog) -> CanaryLog:
    return CanaryLog(**json.loads(json.dumps(log.__dict__)))


def test_set_is_fixed_and_covers_every_task(canaries):
    assert len(canaries) == len({c.id for c in canaries}) == 20
    assert len({c.task for c in canaries}) == 4
    assert set_fingerprint(canaries) == set_fingerprint(build_canaries(per_task=5))
    assert set_fingerprint(canaries) != set_fingerprint(build_canaries(5, seed=8))
    with pytest.raises(ValueError, match="per_task"):
        build_canaries(0)


def test_rules_answer_most_prompts_correctly(canaries):
    results = [ask(offline_client(), c) for c in canaries]
    assert all(conforms for _, conforms, _ in results)
    assert np.mean([right for _, _, right in results]) > 0.9


def test_spacing_is_not_a_change_but_prose_is_invalid(canaries):
    canary = canaries[0]
    plain = ask(offline_client(), canary)
    spaced = MockLLM(lambda s, u: offline_responder(s, u).replace(", ", ",  "))
    assert ask(spaced, canary) == plain
    wrapped = MockLLM(lambda s, u: f"Here it is: {offline_responder(s, u)}")
    digest, conforms, right = ask(wrapped, canary)
    assert digest != plain[0] and not conforms and not right
    assert ask(MockLLM(lambda s, u: "sorry"), canary)[1:] == (False, False)


def test_evidence_has_mean_at_most_one_below_the_limit():
    n, p0 = 30, 0.04
    table = np.array([replay_evidence(x, n, p0) for x in range(n + 1)])
    counts = np.arange(n + 1)
    assert table @ binom.pmf(counts, n, p0) == pytest.approx(1.0)
    assert table @ binom.pmf(counts, n, p0 / 2) < 1.0
    # The same mean rate, concentrated on six prompts.
    assert table @ binom.pmf(counts, 6, 0.2) < 1.0
    assert replay_evidence(5, n, p0) > 10 > 1 > replay_evidence(0, n, p0)
    assert replay_evidence(3, n, 1.0) == 1.0
    with pytest.raises(ValueError, match="events"):
        replay_evidence(31, n, p0)


def test_mean_time_to_a_false_alarm_keeps_the_run_length():
    rng = np.random.default_rng(1)
    n, p0, limit = 20, 0.1, 25
    times = []
    for _ in range(300):
        detector, t = ChangeDetector(p0), 0
        while detector.statistic < limit and t < 2000:
            detector.update(int(rng.binomial(n, p0)), n)
            t += 1
        times.append(t)
    assert np.mean(times) > limit


def test_rate_limit_covers_the_rate():
    assert rate_limit(0, 300) == pytest.approx(1 - 0.05 ** (1 / 300))
    assert rate_limit(0, 100_000) == 0.002
    assert rate_limit(5, 5) == 1.0
    rng = np.random.default_rng(2)
    limits = [rate_limit(int(x), 400) for x in rng.binomial(400, 0.03, size=1000)]
    assert np.mean(np.array(limits) >= 0.03) > 0.93


def test_unchanged_provider_raises_no_alarm(canaries, reference):
    log = fresh(reference)
    for _ in range(5):
        row = replay(offline_client(), canaries, log)
        assert [row[e] for e in EVENTS] == [0, 0, 0]
    assert log.alarms == [] and len(log.replays) == 5


def test_new_wording_is_told_apart_from_wrong_answers(canaries, reference):
    def reworded(system: str, user: str) -> str:
        reply = json.loads(offline_responder(system, user))
        if "summary" in reply:
            reply["summary"] = "We cannot approve the request."
        else:
            return json.dumps(reply, sort_keys=True, separators=(" ,", " :"))
        return json.dumps(reply)

    log = fresh(reference)
    replay(MockLLM(reworded, model=log.model), canaries, log)
    assert log.alarms == ["changed"]

    def wrong(system: str, user: str) -> str:
        reply = json.loads(offline_responder(system, user))
        if "category" in reply:
            reply["category"] = "privacy"
        return json.dumps(reply)

    log = fresh(reference)
    for _ in range(4):
        replay(MockLLM(wrong, model=log.model), canaries, log)
    assert "wrong" in log.alarms and "invalid" not in log.alarms


def test_reference_needs_the_same_set_and_model(canaries, reference):
    with pytest.raises(ValueError, match="canary set"):
        replay(offline_client(), canaries[:5], fresh(reference))
    with pytest.raises(ValueError, match="model"):
        replay(MockLLM(offline_responder, model="other"), canaries, fresh(reference))
    with pytest.raises(ValueError, match="runs"):
        record_reference(offline_client(), canaries, runs=2)
    with pytest.raises(ValueError, match="answered correctly"):
        record_reference(MockLLM(lambda s, u: "no"), canaries, runs=4)


def test_study_separates_the_kinds_of_change():
    table = detection_study(before=30, after=40, repeats=30).set_index("change")
    assert table["false_alarm"].max() <= 0.1
    assert table.loc["no change", "detected"] <= 0.1
    reworded = table.loc["new wording, same answers"]
    assert reworded["median_delay"] == 1 and reworded["detected_wrong"] <= 0.1
    assert table.loc["10 points more wrong answers", "median_delay_wrong"] <= 3


def test_cli_records_replays_and_fails_on_an_alarm(tmp_path, capsys):
    path = tmp_path / "canary.json"
    argv = ["--log", str(path), "--n", "8", "--runs", "4"]
    assert main(["canary", "reference", *argv]) == 0
    with pytest.raises(SystemExit, match="exists"):
        main(["canary", "reference", *argv])
    assert main(["canary", "replay", *argv, "--fail-on-alarm"]) == 0
    assert "alarm: none" in capsys.readouterr().out
    log = CanaryLog.load(path)
    log.digests = dict.fromkeys(log.digests, "x")
    log.save(path)
    for _ in range(2):
        status = main(["canary", "replay", *argv, "--fail-on-alarm"])
    assert status == 1 and "alarm: changed" in capsys.readouterr().out
