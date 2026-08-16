"""Regression tests for the 480s evolution timeout budget (t_316c92c4).

Covers the fixes from the web-research root-cause analysis
(workspace/evolution/root-cause-web-research-20260731.md):

1. make_lm() bounds per-call LLM timeout/retries — a stalled API call can no
   longer hang for 600s+ (litellm default) and blow the whole 480s budget.
2. evaluate_holdout() enforces an in-process wall-clock budget and returns a
   PARTIAL result (budget_exceeded=True) instead of the gtimeout wrapper
   SIGKILLing the process with no output at all.
3. Holdout score caching makes warm runs skip the 144-call holdout phase
   (24 examples x 3 samples x 2 programs) entirely.
4. The in-process budget watchdog + checkpoint write give a diagnosable,
   timeout-compatible (exit 124) partial exit when GEPA consumes the budget
   (verified failure: cold-cache GEPA phase took 439s of 480s).
"""

import hashlib
import json
import time
from types import SimpleNamespace

from evolution.skills.evolve_skill import (
    BUDGET_EXIT_CODE,
    DEFAULT_LLM_RETRIES,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    FRESH_ENV,
    HOLDOUT_CACHE_KEY_SCHEMA,
    HOLDOUT_HEADROOM_SECONDS,
    HOLDOUT_SKIP_THRESHOLD_SECONDS,
    MODEL_VERSION_ENV,
    WATCHDOG_LEAD_SECONDS,
    _holdout_cache_key,
    _load_score_cache,
    eval_model_version,
    evaluate_holdout,
    make_lm,
    write_checkpoint,
)


class FakeModule:
    """Duck-typed SkillModule: callable with task_input, controllable delay."""

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.calls = 0

    def __call__(self, task_input):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        return SimpleNamespace(output=f"response to {task_input}")


def _examples(n: int):
    return [SimpleNamespace(task_input=f"task {i}") for i in range(n)]


def _metric(ex, pred):
    return 0.5


def _key_fn(ex, program, sample_idx):
    return f"{ex.task_input}|{program}|{sample_idx}"


class TestMakeLm:
    def test_per_call_timeout_is_bounded(self):
        lm = make_lm("deepseek/deepseek-chat")
        # dspy passes kwargs through to litellm; the litellm default is 600s,
        # which alone exceeds the 480s run budget.
        timeout = lm.kwargs.get("timeout") or 600
        assert timeout <= DEFAULT_LLM_TIMEOUT_SECONDS

    def test_retries_are_capped(self):
        lm = make_lm("deepseek/deepseek-chat")
        assert lm.num_retries <= DEFAULT_LLM_RETRIES


class TestHoldoutBudgetGuard:
    def test_returns_partial_result_when_budget_exceeded(self):
        base = FakeModule(delay=0.05)
        evolved = FakeModule(delay=0.05)
        exs = _examples(6)
        result = evaluate_holdout(
            exs, base, evolved, samples=1, metric=_metric,
            max_budget_seconds=0.3,
        )
        # Contract (t_58d11de6): a partial result, never a crash. The exact
        # number of complete examples is timing-dependent — per-call overhead
        # on a loaded machine can exceed the budget before one full example
        # finishes, so 0 complete examples is a legal graceful outcome (the
        # caller reports "PARTIAL result (0/N examples)" instead of the
        # gtimeout SIGKILL). The old strict ``0 < evaluated`` assertion
        # flaked under load.
        assert result["budget_exceeded"] is True
        assert 0 <= result["examples_evaluated"] < len(exs)
        assert len(result["baseline_scores"]) == result["examples_evaluated"]
        assert len(result["evolved_scores"]) == result["examples_evaluated"]
        # Each complete example makes exactly 2 calls; the budget check runs
        # per-sample, so the interrupted example may add at most 1 baseline
        # call before the loop stops.
        assert 2 * result["examples_evaluated"] <= result["calls_made"] <= 2 * result["examples_evaluated"] + 1

    def test_completes_within_generous_budget(self):
        base = FakeModule(delay=0.001)
        evolved = FakeModule(delay=0.001)
        exs = _examples(4)
        t0 = time.monotonic()
        result = evaluate_holdout(
            exs, base, evolved, samples=3, metric=_metric,
            max_budget_seconds=10.0,
        )
        elapsed = time.monotonic() - t0
        assert result["budget_exceeded"] is False
        assert result["examples_evaluated"] == len(exs)
        assert len(result["baseline_scores"]) == len(exs)
        assert len(result["evolved_scores"]) == len(exs)
        assert elapsed < 10.0

    def test_zero_budget_yields_clean_partial(self):
        exs = _examples(2)
        result = evaluate_holdout(
            exs, FakeModule(), FakeModule(), samples=3, metric=_metric,
            max_budget_seconds=0.0,
        )
        assert result["budget_exceeded"] is True
        assert result["examples_evaluated"] == 0
        assert result["baseline_scores"] == []
        assert result["evolved_scores"] == []


class TestBudgetWatchdog:
    def test_exit_code_is_timeout_compatible(self):
        # 124 == gtimeout's exit code: cron-evolve.sh auto-retries on it
        # instead of misclassifying the run as an API error.
        assert BUDGET_EXIT_CODE == 124

    def test_layering_is_sane(self):
        # Watchdog fires (max_budget - lead) before gtimeout; holdout skip
        # kicks in with more headroom than the watchdog lead, so the graceful
        # path always wins before the hard exit.
        assert WATCHDOG_LEAD_SECONDS < HOLDOUT_SKIP_THRESHOLD_SECONDS
        assert HOLDOUT_HEADROOM_SECONDS < HOLDOUT_SKIP_THRESHOLD_SECONDS

    def test_write_checkpoint_persists(self, tmp_path):
        p = tmp_path / "output" / "web-research" / "budget_checkpoint.json"
        write_checkpoint({"phase": "gepa", "timed_out": False}, p)
        saved = json.loads(p.read_text())
        assert saved["phase"] == "gepa"
        assert saved["timed_out"] is False


class TestHoldoutScoreCache:
    def test_warm_run_skips_llm_calls(self):
        base = FakeModule()
        evolved = FakeModule()
        exs = _examples(3)
        cache = {}
        evaluate_holdout(
            exs, base, evolved, samples=1, metric=_metric,
            score_cache=cache, cache_key=_key_fn,
        )
        calls_after_first = base.calls + evolved.calls
        assert calls_after_first == len(exs) * 2  # 3 examples x 2 programs

        result = evaluate_holdout(
            exs, base, evolved, samples=1, metric=_metric,
            score_cache=cache, cache_key=_key_fn,
        )
        assert result["cache_hits"] == len(exs) * 2
        assert base.calls + evolved.calls == calls_after_first  # zero new calls

    def test_cache_key_is_stable_and_sensitive(self):
        k1 = _holdout_cache_key("deepseek/deepseek-chat", "abc123", "baseline", "task 1", 0)
        k2 = _holdout_cache_key("deepseek/deepseek-chat", "abc123", "baseline", "task 1", 0)
        k3 = _holdout_cache_key("deepseek/deepseek-chat", "abc123", "baseline", "task 1", 1)
        k4 = _holdout_cache_key("deepseek/deepseek-chat", "abc123", "evolved", "task 1", 0)
        k5 = _holdout_cache_key("deepseek/deepseek-chat", "diffhash", "baseline", "task 1", 0)
        assert k1 == k2
        assert len({k1, k3, k4, k5}) == 4

    def test_cache_key_carries_metric_version(self):
        # t_abfbebb2: scores computed by one fitness metric must never be
        # replayed under another (the Aug 2026 caches hold keyword-overlap
        # fallback scores). The key must differ when the metric identity
        # differs, and stay stable for the same identity.
        def key(metric_version: str = "") -> str:
            return _holdout_cache_key(
                "deepseek/deepseek-chat", "abc123", "baseline", "task 1", 0,
                metric_version=metric_version,
            )
        k_embed = key("sentence-transformers/all-MiniLM-L6-v2")
        k_embed_again = key("sentence-transformers/all-MiniLM-L6-v2")
        k_fallback = key("keyword-overlap-fallback")
        k_none = key()
        assert k_embed == k_embed_again
        assert k_embed != k_fallback
        assert k_embed != k_none

    def test_cache_key_carries_model_version(self):
        # t_e3ae2041: the key must invalidate when the eval MODEL VERSION
        # changes (deepseek-chat silently served new weights under the same
        # name — the suspected cause of the Aug 2026 short-form-video drift),
        # while staying stable for the same (model name, model version) pair.
        def key(model_version: str = "") -> str:
            return _holdout_cache_key(
                "deepseek/deepseek-chat", "abc123", "baseline", "task 1", 0,
                metric_version="1:sentence-transformers/all-MiniLM-L6-v2",
                model_version=model_version,
            )
        k_unknown = key("unknown")
        k_unknown_again = key("unknown")
        k_pinned = key("deepseek-chat@2026-08-12")
        k_other_model = _holdout_cache_key(
            "deepseek/deepseek-reasoner", "abc123", "baseline", "task 1", 0,
            metric_version="1:sentence-transformers/all-MiniLM-L6-v2",
            model_version="unknown",
        )
        assert k_unknown == k_unknown_again
        assert k_unknown != k_pinned
        assert k_unknown != k_other_model  # model NAME change also invalidates

    def test_cache_key_schema_tag(self):
        # t_e3ae2041: the schema tag is part of the key, so a future schema
        # bump invalidates every entry written under the old schema even if
        # all other components are identical. v3 (t_eb2bf109): the rubric
        # content joined the key.
        assert HOLDOUT_CACHE_KEY_SCHEMA == "v3"
        k1 = _holdout_cache_key("deepseek/deepseek-chat", "abc123", "baseline", "task 1", 0)
        # Simulate an entry written under the pre-versioning schema (no tag,
        # no metric/model versions): the raw pre-v2 string differs, so its
        # md5 can never equal a v3 key.
        legacy_raw = "deepseek/deepseek-chat|abc123|baseline|%s|task 1|0" % (
            hashlib.md5(b"").hexdigest()[:12],
        )
        legacy = hashlib.md5(legacy_raw.encode("utf-8")).hexdigest()
        assert k1 != legacy

    def test_cache_key_carries_expected_behavior(self):
        # t_eb2bf109: the dataset rebuild rewrote every rubric while keeping
        # many task_inputs identical — a task_input-only key would replay
        # OLD-rubric scores under the NEW dataset. The key must invalidate
        # on a rubric-content change and stay stable for identical rubrics.
        def key(rubric: str = "") -> str:
            return _holdout_cache_key(
                "deepseek/deepseek-chat", "abc123", "baseline",
                "what's on the board right now", 0,
                metric_version="1:sentence-transformers/all-MiniLM-L6-v2",
                model_version="unknown",
                expected_behavior=rubric,
            )
        k_same_a = key("rubric A")
        k_same_b = key("rubric A")
        k_new = key("rubric B (independent rewrite)")
        assert k_same_a == k_same_b
        assert k_same_a != k_new
        # Old callers (no rubric) must not collide with rubric-carrying keys.
        k_legacy = key()
        assert k_legacy != k_same_a

    def test_model_version_env_pin(self, monkeypatch):
        # t_e3ae2041: EVOLVE_MODEL_VERSION pins the model-version component
        # of every holdout cache key. Default "unknown"; pinning after a
        # detected drift invalidates all "unknown"-keyed entries.
        monkeypatch.delenv(MODEL_VERSION_ENV, raising=False)
        assert eval_model_version() == "unknown"
        monkeypatch.setenv(MODEL_VERSION_ENV, "deepseek-chat@2026-08-12")
        assert eval_model_version() == "deepseek-chat@2026-08-12"
        k_before = _holdout_cache_key(
            "deepseek/deepseek-chat", "abc123", "baseline", "task 1", 0,
            metric_version="1:sentence-transformers/all-MiniLM-L6-v2",
            model_version="unknown",
        )
        k_after = _holdout_cache_key(
            "deepseek/deepseek-chat", "abc123", "baseline", "task 1", 0,
            metric_version="1:sentence-transformers/all-MiniLM-L6-v2",
            model_version="deepseek-chat@2026-08-12",
        )
        assert k_before != k_after

    def test_load_score_cache_fresh_skips_file(self, tmp_path):
        # t_e3ae2041: a fresh run must not replay ANY cached score, even one
        # written under the current versioned key. --fresh / EVOLVE_FRESH=1
        # routes through _load_score_cache(..., fresh=True) -> {}.
        p = tmp_path / "holdout_scores.json"
        p.write_text('{"some": 0.9, "cached": 0.354}')
        assert _load_score_cache(p, fresh=False) == {"some": 0.9, "cached": 0.354}
        assert _load_score_cache(p, fresh=True) == {}
        # Missing file and corrupt file both degrade to {} (never crash).
        assert _load_score_cache(tmp_path / "missing.json", fresh=False) == {}
        bad = tmp_path / "corrupt.json"
        bad.write_text("{not json")
        assert _load_score_cache(bad, fresh=False) == {}

    def test_fresh_env_var(self, monkeypatch):
        # t_e3ae2041: EVOLVE_FRESH=1 is the env alternative to --fresh; the
        # --fresh flag alone also enables it.
        from evolution.skills.evolve_skill import _fresh_enabled
        monkeypatch.delenv(FRESH_ENV, raising=False)
        assert _fresh_enabled(fresh_flag=False) is False
        assert _fresh_enabled(fresh_flag=True) is True
        monkeypatch.setenv(FRESH_ENV, "1")
        assert _fresh_enabled(fresh_flag=False) is True
        assert _fresh_enabled(fresh_flag=True) is True
        monkeypatch.setenv(FRESH_ENV, "0")
        assert _fresh_enabled(fresh_flag=False) is False  # only "1" enables

    def test_make_lm_cache_flag(self):
        # t_e3ae2041: make_lm(cache=False) disables dspy's request cache so
        # a fresh verification run makes live LLM calls instead of replaying
        # ~/.dspy_cache entries.
        lm_cached = make_lm("deepseek/deepseek-chat", cache=True)
        lm_fresh = make_lm("deepseek/deepseek-chat", cache=False)
        assert lm_cached.cache is True
        assert lm_fresh.cache is False
