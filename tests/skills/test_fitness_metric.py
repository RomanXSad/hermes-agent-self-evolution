"""Tests for skill_fitness_metric's verbosity cost and fallback observability.

Root cause (t_58d11de6, web-research 2026-08-04): both scoring branches
rewarded verbosity — keyword overlap rises as a longer output recites more
expected keywords, and the embedding branch added a length bonus up to 2x
expected — so GEPA grew the skill body (+56.5%) to make outputs longer and
score higher. P2 adds a length-based cost (see _verbosity_penalty); P3 makes
the silent keyword-overlap fallback observable (one-time warning).
"""

import dspy
import pytest

from evolution.core import fitness
from evolution.core.fitness import (
    _verbosity_penalty,
    embedding_scorer_available,
    skill_fitness_metric,
)


@pytest.fixture(autouse=True)
def _reset_fallback_warning():
    fitness._EMBEDDING_FALLBACK_WARNED = False
    yield
    fitness._EMBEDDING_FALLBACK_WARNED = False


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


class TestKeywordBranchVerbosityCost:
    def test_verbose_output_scores_lower_than_concise(self, monkeypatch):
        # Force the keyword-overlap fallback branch.
        monkeypatch.setattr(fitness, "_get_embedding_scorer", lambda: None)

        expected = ("produce a structured report with sources, dates, "
                    "numbers, and citations")
        # Concise: exactly the expected keywords, at expected length.
        concise = skill_fitness_metric(_example(expected), _prediction(expected))
        # Verbose: same keywords recited at 3x length (padding words).
        verbose_out = (expected + " and also " + "extra detail " * 10).strip()
        verbose = skill_fitness_metric(_example(expected), _prediction(verbose_out))

        assert concise > verbose
        # The verbose output still recites every expected keyword (overlap
        # 1.0 -> raw 1.0), so the gap must come from the verbosity cost.
        assert concise == pytest.approx(1.0)
        assert verbose == pytest.approx(1.0 - _verbosity_penalty(verbose_out, expected))

    def test_empty_output_scores_zero(self, monkeypatch):
        monkeypatch.setattr(fitness, "_get_embedding_scorer", lambda: None)
        assert skill_fitness_metric(_example("expect"), _prediction("")) == 0.0


class TestEmbeddingBranchVerbosityCost:
    def test_verbosity_penalty_applied_to_embedding_branch(self, monkeypatch):
        # Fake a perfect embedding similarity so only the length components
        # move: a 2x-length output must score below an expected-length one.
        monkeypatch.setattr(fitness, "_embedding_similarity", lambda e, a: 0.9)

        expected = "expected behavior text of moderate length"
        base = skill_fitness_metric(_example(expected), _prediction(expected))
        verbose = skill_fitness_metric(
            _example(expected), _prediction(expected + " and more words " * 8)
        )
        assert base > verbose
        assert 0.0 <= verbose <= base


class TestEmbeddingFallbackObservability:
    def test_warns_once_when_scorer_unavailable(self, monkeypatch, capsys):
        monkeypatch.setattr(fitness, "_get_embedding_scorer", lambda: None)
        assert fitness._EMBEDDING_FALLBACK_WARNED is False

        skill_fitness_metric(_example("expected"), _prediction("output"))
        assert fitness._EMBEDDING_FALLBACK_WARNED is True
        out = capsys.readouterr().out
        assert "KEYWORD-OVERLAP fallback" in out

        # Second call stays quiet (one-time warning per process).
        skill_fitness_metric(_example("expected"), _prediction("output again"))
        out2 = capsys.readouterr().out
        assert "KEYWORD-OVERLAP fallback" not in out2

    def test_no_warning_when_scorer_available(self, monkeypatch, capsys):
        # Scorer present and usable: embedding branch taken, no fallback
        # warning. The fake scorer is never actually invoked — the metric's
        # embedding branch is entered via a positive _embedding_similarity.
        monkeypatch.setattr(fitness, "_get_embedding_scorer", lambda: object())
        monkeypatch.setattr(fitness, "_embedding_similarity", lambda e, a: 0.5)
        assert embedding_scorer_available() is True
        skill_fitness_metric(_example("expected"), _prediction("output"))
        assert "KEYWORD-OVERLAP fallback" not in capsys.readouterr().out
