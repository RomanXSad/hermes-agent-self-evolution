"""Tests for skill_fitness_metric: verbosity cost and FATAL missing-embedding behavior.

Root cause (t_58d11de6, web-research 2026-08-04): both scoring branches
rewarded verbosity — keyword overlap rises as a longer output recites more
expected keywords, and the embedding branch added a length bonus up to 2x
expected — so GEPA grew the skill body (+56.5%) to make outputs longer and
score higher. P2 adds a length-based cost (see _verbosity_penalty).

P3 (t_abfbebb2) makes the fallback FATAL: when sentence-transformers is
missing, skill_fitness_metric previously degraded silently to keyword
overlap (verbosity-rewarding) on EVERY run, so GEPA optimized a different
metric than the one recorded in metrics.json. The fallback is removed —
the metric raises FitnessMetricError instead, and current_metric_id()
reports which embedding model actually scored.
"""

import dspy
import pytest

from evolution.core import fitness
from evolution.core.fitness import (
    FitnessMetricError,
    _verbosity_penalty,
    current_metric_id,
    embedding_scorer_available,
    skill_fitness_metric,
)


def _example(expected: str, task: str = "research X"):
    return dspy.Example(task_input=task, expected_behavior=expected)


def _prediction(output: str):
    return dspy.Prediction(output=output)


class TestVerbosityPenalty:
    def test_output_at_or_under_expected_length_is_free(self):
        assert _verbosity_penalty("short", "short") == 0.0
        assert _verbosity_penalty("a" * 100, "b" * 100) == 0.0
        assert _verbosity_penalty("a" * 50, "b" * 100) == 0.0  # shorter = free

    def test_longer_output_ramps_to_cap(self):
        # t_efc5a4be change 5: smooth relative curve 0.3 * (1 - 1/ratio).
        # The old ramp saturated at 0.3 for every ratio >= 1.2 (a constant
        # offset that floored weak examples to 0); the new curve rises
        # gently and is only asymptotic to 0.3.
        assert _verbosity_penalty("a" * 110, "b" * 100) == pytest.approx(0.3 * (1 - 1 / 1.1))
        assert _verbosity_penalty("a" * 120, "b" * 100) == pytest.approx(0.05)   # 1.2x
        assert _verbosity_penalty("a" * 150, "b" * 100) == pytest.approx(0.10)   # 1.5x
        assert _verbosity_penalty("a" * 200, "b" * 100) == pytest.approx(0.15)   # 2x
        assert _verbosity_penalty("a" * 300, "b" * 100) == pytest.approx(0.20)   # 3x
        # Monotone increasing, asymptotic to (never reaching) 0.3.
        assert _verbosity_penalty("a" * 10000, "b" * 100) < 0.3
        assert _verbosity_penalty("a" * 400, "b" * 100) > _verbosity_penalty("a" * 300, "b" * 100)

    def test_degenerate_inputs_never_penalize(self):
        assert _verbosity_penalty("", "") == 0.0
        assert _verbosity_penalty("content", "") == 0.0  # no expected length


class TestFatalFallback:
    """t_abfbebb2: no silent keyword-overlap fallback — a missing embedding
    scorer RAISES instead of returning verbosity-rewarding proxy scores."""

    def test_raises_when_embeddings_unavailable(self, monkeypatch):
        monkeypatch.setattr(fitness, "_get_embedding_scorer", lambda: None)
        with pytest.raises(FitnessMetricError, match="sentence-transformers"):
            skill_fitness_metric(_example("expected"), _prediction("output"))

    def test_raises_for_verbose_output_too(self, monkeypatch):
        # Even a long, keyword-rich output must NOT score via keyword overlap
        # when embeddings are missing — that is exactly the silent
        # verbosity-rewarding path this ticket removes.
        monkeypatch.setattr(fitness, "_get_embedding_scorer", lambda: None)
        expected = "produce a structured report with sources, dates, numbers, and citations"
        verbose_out = (expected + " and also " + "extra detail " * 10).strip()
        with pytest.raises(FitnessMetricError):
            skill_fitness_metric(_example(expected), _prediction(verbose_out))

    def test_fallback_code_removed(self):
        # Structural guard: the keyword-overlap branch and its one-time
        # warning are gone entirely, so no future edit can resurrect them.
        assert not hasattr(fitness, "_keyword_overlap")
        assert not hasattr(fitness, "_warn_embedding_fallback")
        assert not hasattr(fitness, "_EMBEDDING_FALLBACK_WARNED")

    def test_empty_output_scores_zero_before_scorer_check(self, monkeypatch):
        # Empty output short-circuits to 0.0 without requiring embeddings
        # (kept from the original metric; degenerate predictions are not a
        # metric-identity question).
        monkeypatch.setattr(fitness, "_get_embedding_scorer", lambda: None)
        assert skill_fitness_metric(_example("expect"), _prediction("")) == 0.0


class TestEmbeddingBranchVerbosityCost:
    def test_verbosity_penalty_applied_to_embedding_branch(self, monkeypatch):
        # Fake a perfect embedding similarity so only the length components
        # move: a 2x-length output must score below an expected-length one.
        monkeypatch.setattr(fitness, "_get_embedding_scorer", lambda: object())
        monkeypatch.setattr(fitness, "_embedding_similarity", lambda e, a: 0.9)

        expected = "expected behavior text of moderate length"
        base = skill_fitness_metric(_example(expected), _prediction(expected))
        verbose = skill_fitness_metric(
            _example(expected), _prediction(expected + " and more words " * 8)
        )
        assert base > verbose
        assert 0.0 <= verbose <= base

    def test_zero_similarity_is_embedding_branch_not_fallback(self, monkeypatch):
        # t_abfbebb2: the old `if emb_score > 0.0` gate silently routed
        # zero-similarity (orthogonal) embeddings into the keyword fallback.
        # With the fallback removed, similarity 0.0 must still score via the
        # embedding formula (length-aware base only) and never raise.
        monkeypatch.setattr(fitness, "_get_embedding_scorer", lambda: object())
        monkeypatch.setattr(fitness, "_embedding_similarity", lambda e, a: 0.0)

        score = skill_fitness_metric(_example("expected behavior text"), _prediction("unrelated words here"))
        assert 0.0 <= score < 1.0  # base component only: 0.3 * 0.3 + ... < 1


class TestMetricIdentity:
    def test_current_metric_id_raises_when_scorer_unavailable(self, monkeypatch):
        monkeypatch.setattr(fitness, "_get_embedding_scorer", lambda: None)
        with pytest.raises(FitnessMetricError, match="sentence-transformers"):
            current_metric_id()

    def test_current_metric_id_returns_embedding_model_when_available(self, monkeypatch):
        monkeypatch.setattr(fitness, "_get_embedding_scorer", lambda: object())
        assert current_metric_id() == fitness.EMBEDDING_MODEL_NAME

    def test_metric_runs_without_raise_when_scorer_available(self, monkeypatch):
        monkeypatch.setattr(fitness, "_get_embedding_scorer", lambda: object())
        monkeypatch.setattr(fitness, "_embedding_similarity", lambda e, a: 0.5)
        assert embedding_scorer_available() is True
        score = skill_fitness_metric(_example("expected"), _prediction("output"))
        assert 0.0 <= score <= 1.0
