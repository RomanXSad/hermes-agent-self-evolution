"""Tests for the LLM cost-accounting block (t_686b72e6).

The evolution pipeline used to report cost as a duration formula
($0.005/s in cron-evolve.sh), which is not auditable: a cache-replay run
(0 live LLM calls) "cost" the same as a full live run. These tests cover
the replacement: real token usage captured via a litellm success callback,
measured USD cost from the single LLM_PRICES table, and the clearly
labeled fallbacks (cost_usd_estimated / cost_usd_duration_approx).
"""

import types

import pytest

from evolution.skills.evolve_skill import (
    AVG_TOKENS_PER_CALL_ESTIMATE,
    DEFAULT_LLM_PRICE,
    LLM_PRICES,
    UsageTracker,
    build_cost_accounting_metrics,
    register_usage_tracker,
)


def make_usage(prompt=0, completion=0, cached=0):
    """Fake litellm Usage object (litellm 1.96 normalizes deepseek's
    prompt_cache_hit_tokens into usage.prompt_tokens_details.cached_tokens)."""
    details = types.SimpleNamespace(cached_tokens=cached) if cached else None
    return types.SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=details,
    )


def make_response(usage):
    return types.SimpleNamespace(usage=usage)


def call_tracker(tracker, model="deepseek/deepseek-chat", usage=None, kwargs=None):
    """Simulate a litellm success-callback invocation."""
    tracker.on_success(
        {"model": model, **(kwargs or {})},
        make_response(usage),
        None,
        None,
    )


class TestUsageTracker:
    def test_accumulates_prompt_completion_and_cached_tokens(self):
        t = UsageTracker()
        call_tracker(t, usage=make_usage(prompt=1000, completion=200, cached=400))
        call_tracker(t, usage=make_usage(prompt=500, completion=100))
        snap = t.snapshot()
        assert snap["live_calls"] == 2
        assert snap["prompt_tokens"] == 1500
        assert snap["prompt_tokens_cached"] == 400
        assert snap["completion_tokens"] == 300
        assert snap["total_tokens"] == 1800
        assert snap["by_model"]["deepseek/deepseek-chat"] == {
            "live_calls": 2, "prompt_tokens": 1500,
            "prompt_tokens_cached": 400, "completion_tokens": 300,
        }

    def test_per_model_breakdown(self):
        t = UsageTracker()
        call_tracker(t, model="deepseek/deepseek-chat", usage=make_usage(prompt=100, completion=10))
        call_tracker(t, model="openai/gpt-4.1", usage=make_usage(prompt=50, completion=5))
        snap = t.snapshot()
        assert set(snap["by_model"]) == {"deepseek/deepseek-chat", "openai/gpt-4.1"}
        assert snap["live_calls"] == 2

    def test_usage_none_is_ignored_not_fatal(self):
        t = UsageTracker()
        call_tracker(t, usage=None)
        call_tracker(t, usage=make_usage(prompt=10, completion=1))
        assert t.snapshot()["live_calls"] == 1

    def test_malformed_response_never_raises(self):
        t = UsageTracker()
        # Not even a response object
        t.on_success({}, None, None, None)
        # usage without expected attrs
        t.on_success({"model": "x"}, types.SimpleNamespace(usage="junk"), None, None)
        # prompt_tokens_details without cached_tokens
        u = types.SimpleNamespace(
            prompt_tokens="10", completion_tokens=None,
            prompt_tokens_details=types.SimpleNamespace(),
        )
        t.on_success({"model": "x"}, types.SimpleNamespace(usage=u), None, None)
        snap = t.snapshot()
        assert snap["prompt_tokens"] == 10
        assert snap["completion_tokens"] == 0
        assert snap["prompt_tokens_cached"] == 0

    def test_snapshot_is_detached_copy(self):
        t = UsageTracker()
        call_tracker(t, usage=make_usage(prompt=10, completion=1))
        snap = t.snapshot()
        snap["live_calls"] = 999
        assert t.snapshot()["live_calls"] == 1


class TestCostUsd:
    def test_hand_computed_math(self):
        # 1M uncached prompt @ 0.27/1M = 0.27
        # 500K cached prompt @ 0.07/1M  = 0.035
        # 200K completion @ 1.10/1M     = 0.22
        # total = 0.525
        t = UsageTracker()
        call_tracker(t, usage=make_usage(prompt=1_500_000, completion=200_000, cached=500_000))
        assert t.cost_usd() == pytest.approx(0.525, abs=1e-6)

    def test_zero_usage_is_zero_cost(self):
        assert UsageTracker().cost_usd() == 0.0

    def test_cache_replay_run_costs_zero(self):
        # 0 live calls (dspy cache hits never reach litellm) -> $0.00
        assert UsageTracker().cost_usd() == 0.0

    def test_unknown_model_uses_default_price(self):
        t = UsageTracker()
        call_tracker(t, model="deepseek/deepseek-chat", usage=make_usage(prompt=1_000_000, completion=0))
        assert t.cost_usd() == pytest.approx(DEFAULT_LLM_PRICE["input_per_1m"], abs=1e-6)

    def test_normalized_model_alias_resolves_same_price(self):
        # litellm drops the provider prefix in callback kwargs
        # ("deepseek/deepseek-chat" -> "deepseek-chat"); both must price the same.
        t = UsageTracker()
        call_tracker(t, model="deepseek-chat", usage=make_usage(prompt=1_000_000, completion=0))
        assert t.cost_usd() == pytest.approx(
            LLM_PRICES["deepseek/deepseek-chat"]["input_per_1m"], abs=1e-6
        )
        assert LLM_PRICES["deepseek-chat"] is LLM_PRICES["deepseek/deepseek-chat"]

    def test_custom_price_table_override(self):
        t = UsageTracker()
        call_tracker(t, usage=make_usage(prompt=1_000_000, completion=0))
        custom = {"deepseek/deepseek-chat": {
            "input_per_1m": 1.0, "input_cache_hit_per_1m": 0.5, "output_per_1m": 2.0,
        }}
        assert t.cost_usd(prices=custom) == pytest.approx(1.0, abs=1e-6)


class TestBuildCostAccountingMetrics:
    def test_measured_path(self):
        t = UsageTracker()
        call_tracker(t, usage=make_usage(prompt=1_000_000, completion=1_000_000))
        m = build_cost_accounting_metrics(t, usage_captured=True, elapsed_seconds=100)
        assert m["cost_source"] == "measured"
        assert m["cost_usd_measured"] == pytest.approx(
            LLM_PRICES["deepseek/deepseek-chat"]["input_per_1m"]
            + LLM_PRICES["deepseek/deepseek-chat"]["output_per_1m"],
            abs=1e-6,
        )
        assert m["cost_usd_estimated"] is None
        assert m["cost_usd_duration_approx"] == pytest.approx(0.5)  # 100s * 0.005
        assert m["usage"]["live_calls"] == 1
        assert "price_table" in m and "cost_formula" in m

    def test_measured_cache_replay_is_zero(self):
        t = UsageTracker()
        m = build_cost_accounting_metrics(t, usage_captured=True, elapsed_seconds=308)
        assert m["cost_usd_measured"] == 0.0  # 0 live calls -> $0, NOT $1.54
        assert m["cost_usd_duration_approx"] == pytest.approx(1.54)  # legacy value kept, labeled

    def test_estimated_path_when_capture_unavailable(self):
        t = UsageTracker()
        m = build_cost_accounting_metrics(t, usage_captured=False, elapsed_seconds=100, holdout_calls_made=10)
        assert m["cost_source"] == "estimated"
        assert m["cost_usd_measured"] is None
        assert m["cost_usd_estimated"] is not None
        p = DEFAULT_LLM_PRICE
        expected_input = 10 * AVG_TOKENS_PER_CALL_ESTIMATE * 0.6
        expected_output = 10 * AVG_TOKENS_PER_CALL_ESTIMATE * 0.4
        expected = (expected_input * p["input_per_1m"] + expected_output * p["output_per_1m"]) / 1e6
        assert m["cost_usd_estimated"] == pytest.approx(expected, abs=1e-6)
        assert "live_calls x" in m["cost_formula"]

    def test_duration_approx_has_floor(self):
        t = UsageTracker()
        m = build_cost_accounting_metrics(t, usage_captured=False, elapsed_seconds=10)
        assert m["cost_usd_duration_approx"] == pytest.approx(0.3)  # max(10*0.005, 0.3)


class TestRegisterUsageTracker:
    def test_returns_false_when_litellm_unavailable(self, monkeypatch):
        import builtins
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "litellm":
                raise ImportError("no litellm")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        assert register_usage_tracker(UsageTracker()) is False

    def test_registers_via_manager(self, monkeypatch):
        class FakeManager:
            def __init__(self):
                self.cbs = []

            def add_litellm_success_callback(self, cb):
                self.cbs.append(cb)

        class FakeLitellm:
            logging_callback_manager = FakeManager()

        monkeypatch.setitem(
            __import__("sys").modules, "litellm", FakeLitellm(),
        )
        t = UsageTracker()
        assert register_usage_tracker(t) is True
        assert FakeLitellm.logging_callback_manager.cbs == [t.on_success]
