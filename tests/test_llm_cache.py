import json

import pytest

from credit_risk.explain.reason_codes import REASON_TEXT, ReasonCode
from credit_risk.llm.cache import (
    Budget,
    BudgetedClient,
    BudgetExceeded,
    CachingClient,
    ResponseCache,
    cache_key,
    load_budgets,
)
from credit_risk.llm.client import LLMResponse, MockLLM, UsageLog
from credit_risk.llm.notices import generate_notice


class SlowMock(MockLLM):
    def __init__(self, latency, **kwargs):
        super().__init__(**kwargs)
        self.latency = latency

    def complete(self, system, user, **kwargs):
        r = super().complete(system, user, **kwargs)
        return LLMResponse(
            r.text, r.model, r.prompt_tokens, r.completion_tokens, self.latency
        )


def test_key_depends_on_every_input():
    base = cache_key("m", "s", "u", temperature=0.0)
    assert base == cache_key("m", "s", "u", temperature=0.0)
    assert base != cache_key("m2", "s", "u", temperature=0.0)
    assert base != cache_key("m", "s2", "u", temperature=0.0)
    assert base != cache_key("m", "s", "u2", temperature=0.0)
    assert base != cache_key("m", "s", "u", temperature=0.0, max_tokens=10)


def test_cache_hit_skips_provider():
    llm = MockLLM()
    client = CachingClient(llm)
    first = client.complete("s", "u")
    second = client.complete("s", "u")
    assert second.text == first.text and second.cached and not first.cached
    assert len(llm.calls) == 1
    assert client.cache.hit_rate == 0.5


def test_sampled_calls_bypass_cache():
    llm = MockLLM()
    client = CachingClient(llm)
    client.complete("s", "u", temperature=0.7)
    client.complete("s", "u", temperature=0.7)
    assert len(llm.calls) == 2 and len(client.cache) == 0


def test_ttl_and_persistence(tmp_path):
    now = {"t": 0.0}
    path = tmp_path / "cache.sqlite"
    cache = ResponseCache(path, ttl_s=60, clock=lambda: now["t"])
    response = LLMResponse("x", "m", 1, 1, 0.5)
    cache.put("k", response)
    assert cache.get("k").text == "x"
    now["t"] = 61.0
    assert cache.get("k") is None
    reopened = ResponseCache(path)
    assert reopened.get("k").cached


def test_cached_calls_are_free():
    log = UsageLog(price_per_1k_prompt=1.0)
    log.add(LLMResponse("x", "m", 1000, 0, 0.1))
    log.add(LLMResponse("x", "m", 1000, 0, 0.0, cached=True))
    assert log.cost == pytest.approx(1.0)


def test_call_budget_stops_billed_calls_only():
    llm = MockLLM()
    client = BudgetedClient(llm, "notices", Budget(max_calls=2), cache=ResponseCache())
    client.complete("s", "a")
    client.complete("s", "b")
    client.complete("s", "a")  # cached, still allowed
    with pytest.raises(BudgetExceeded):
        client.complete("s", "c")
    report = client.report()
    assert len(llm.calls) == 2
    assert report["billed_calls"] == 2 and report["calls"] == 3
    assert report["cache_hit_rate"] == pytest.approx(1 / 3, abs=1e-4)


def test_cost_budget_and_latency_breaches():
    usage = UsageLog(price_per_1k_prompt=1.0, price_per_1k_completion=1.0)
    client = BudgetedClient(
        SlowMock(2.0, responder=lambda s, u: "y" * 400),
        "summary",
        Budget(max_cost=0.25, max_latency_s=1.0),
        usage,
    )
    client.complete("", "x" * 400)  # 0.1 + 0.1
    with pytest.raises(BudgetExceeded):
        client.complete("", "x" * 400)
    report = client.report()
    assert report["latency_breaches"] == 1 and not report["within_budget"]
    assert report["p95_latency_s"] == 2.0


def test_notice_falls_back_when_budget_is_used():
    reasons = [ReasonCode("DELINQ", REASON_TEXT["DELINQ"], 1.0)]
    reply = json.dumps(
        {
            "summary": "Not approved.",
            "reasons": [{"code": "DELINQ", "statement": "Past due payments."}],
            "next_steps": "Ask within 60 days.",
        }
    )
    client = BudgetedClient(MockLLM(lambda s, u: reply), "notices", Budget(max_calls=1))
    assert generate_notice(reasons, client).valid
    other = [ReasonCode("UTIL", REASON_TEXT["UTIL"], 1.0)]
    result = generate_notice(other, client)
    assert result.fallback_used and "budget exceeded" in result.errors[0]


def test_budget_validation_and_loading(tmp_path):
    with pytest.raises(ValueError):
        Budget(max_cost=0)
    budgets = load_budgets()
    assert {"adverse_action", "policy_qa"} <= set(budgets)
    path = tmp_path / "b.yaml"
    path.write_text("notices:\n  max_calls: 3\n")
    assert load_budgets(path)["notices"] == Budget(max_calls=3)


def test_retrying_client_does_not_retry_budget_errors():
    from credit_risk.llm.client import RetryingClient

    sleeps = []
    inner = BudgetedClient(MockLLM(), "t", Budget(max_calls=1))
    client = RetryingClient(inner, sleep=sleeps.append)
    client.complete("s", "u")
    with pytest.raises(BudgetExceeded):
        client.complete("s", "v")
    assert sleeps == []


def test_cli_llm_budget(capsys):
    from credit_risk.cli import main

    assert main(["llm-budget", "--passes", "2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cache_hit_rate"] == 0.5
    assert report["within_budget"]
