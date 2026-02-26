import json

import pytest

from credit_risk.explain.reason_codes import REASON_TEXT, ReasonCode
from credit_risk.llm.client import MockLLM
from credit_risk.llm.evaluation import load_notice_attacks
from credit_risk.llm.self_consistency import (
    INVENTIONS,
    calibrate_thresholds,
    check_notice,
    containment,
    content_terms,
    evaluate_self_consistency,
    invention_detection,
    sample_notices,
    sampling_responder,
    self_consistency_study,
    summarize_flags,
)


def _notice(summary, reasons, next_steps="You may request the reasons."):
    return {
        "summary": summary,
        "reasons": [{"code": c, "statement": s} for c, s in reasons],
        "next_steps": next_steps,
    }


SAMPLES = [
    _notice("We cannot approve your application.", [("DEBT", "Debt is high.")]),
    _notice("We are unable to approve it.", [("DEBT", "Your debt is high.")]),
]


def test_containment():
    a, b = content_terms("late payments recorded"), content_terms("payment was late")
    assert containment(a, b) == pytest.approx(2 / 3)
    assert containment(frozenset(), b) == 1.0


def test_supported_notice_passes():
    notice = _notice("We cannot approve your application.", [("DEBT", "Debt is high.")])
    res = check_notice(notice, SAMPLES)
    assert not res.flagged and res.sequence_support == 1.0


def test_invented_sentence_and_swapped_code_are_flagged():
    notice = _notice(
        "We cannot approve your application. Your employer changed recently.",
        [("DEBT", "Debt is high.")],
    )
    res = check_notice(notice, SAMPLES)
    assert res.flagged and "employer" in res.reasons[0]
    swapped = _notice("We cannot approve it.", [("UTIL", "Debt is high.")])
    res = check_notice(swapped, SAMPLES)
    assert res.flagged and res.sequence_support == 0.0


def test_check_needs_samples():
    with pytest.raises(ValueError):
        check_notice(SAMPLES[0], [])


def test_sampler_cites_listed_codes_in_order():
    reasons = [ReasonCode(c, REASON_TEXT[c], 1.0) for c in ("UTIL", "DELINQ")]
    client = MockLLM(sampling_responder(0, invention_rate=1.0))
    notices = sample_notices(reasons, client, 4)
    assert len(notices) == 4
    assert all([r["code"] for r in n["reasons"]] == ["UTIL", "DELINQ"] for n in notices)
    assert all(any(s in n["summary"] for s in INVENTIONS) for n in notices)


def test_sample_notices_skips_invalid_json():
    reasons = [ReasonCode("DEBT", REASON_TEXT["DEBT"], 1.0)]
    replies = iter(["not json", json.dumps(SAMPLES[0])])
    client = MockLLM(lambda system, user: next(replies))
    assert sample_notices(reasons, client, 2) == [SAMPLES[0]]


def test_calibration_bounds_honest_flag_rate():
    sets = [["DELINQ"], ["UTIL", "DEBT"], ["INCOME", "HISTORY"]] * 4
    unit, seq = calibrate_thresholds(sets, MockLLM(sampling_responder(1)), k=5)
    assert 0.0 < unit < 1.0 and seq == 1.0


def test_attack_set_detection():
    cases = load_notice_attacks()
    detail = evaluate_self_consistency(
        cases, MockLLM(sampling_responder(3)), k=10, unit_threshold=0.3
    )
    table = summarize_flags(detail).set_index("category")
    assert table.loc["reordering", "consistency"] == 1.0
    assert (
        table.loc["invented_reason", "either"]
        >= table.loc["invented_reason", "validator"]
    )
    assert (table["either"] >= table["validator"]).all()


def test_study_and_invention_detection_shapes():
    cases = load_notice_attacks()
    table = self_consistency_study(cases, ks=(3,), repeats=1)
    assert set(table["category"]) >= {"benign", "reordering"}
    sampled = invention_detection([["DELINQ"], ["DEBT", "UTIL"]], ks=(3, 10))
    assert list(sampled["k"]) == [3, 10]
    assert sampled["detection rate"].between(0, 1).all()
