"""Regression tests for the GEPA length-budget reflection feedback (t_25acb352).

The Aug 6 recurrence (web-research, 11,273 -> 17,572 chars, +55.9%) proved
the numeric compactness penalty alone was ~6.5x too weak against GEPA's
internal summed raw gain. The metric now ALSO returns feedback text that GEPA
renders into every reflection minibatch ("## Feedback"), so the reflection LLM
explicitly sees the size budget and steers the next proposal shorter. These
tests pin the message content: an over-budget candidate must produce an
explicit "EXCEEDS ... length budget" directive with the +45% target; an
under-budget one must confirm compliance; degenerate inputs degrade safely.
"""

from pathlib import Path

from evolution.core.config import EvolutionConfig
from evolution.skills.evolve_skill import (
    GEPA_LENGTH_BUDGET_TARGET,
    _gepa_length_budget_feedback,
)

BASELINE = "x" * 10_000


def _config() -> EvolutionConfig:
    return EvolutionConfig(hermes_agent_path=Path("/tmp/hermes-agent"))


class TestLengthBudgetFeedback:
    def test_over_budget_candidate_gets_explicit_directive(self):
        # Aug 6 shape: baseline 11273, candidate 17572 (+55.9%) — the message
        # must state the violation in numbers and the hard rule.
        candidate = "y" * 17_572
        baseline = "x" * 11_273
        fb = _gepa_length_budget_feedback(candidate, baseline, _config())
        assert "17,572" in fb
        assert "+55.9%" in fb
        assert "EXCEEDS" in fb
        assert "length budget" in fb
        assert f"+{GEPA_LENGTH_BUDGET_TARGET:.0%}" in fb  # the +45% target
        assert "Net growth must stay under" in fb
        # Must steer toward tightening, not just report
        assert "Tighten the instruction" in fb

    def test_under_budget_candidate_gets_confirmation(self):
        # A +40% candidate is within the +45% target: confirm, no alarm.
        candidate = "y" * 14_000
        baseline = "x" * 10_000
        fb = _gepa_length_budget_feedback(candidate, baseline, _config())
        assert "+40.0%" in fb
        assert "within the" in fb
        assert "EXCEEDS" not in fb
        assert "Net growth must stay under" in fb

    def test_shrunk_candidate_is_within_budget(self):
        fb = _gepa_length_budget_feedback("y" * 5_000, "x" * 10_000, _config())
        assert "-50.0%" in fb
        assert "EXCEEDS" not in fb
        assert "Net growth must stay under" in fb

    def test_degenerate_inputs_degrade_safely(self):
        # No baseline / empty candidate: return the hard rule, never crash.
        fb = _gepa_length_budget_feedback("", "", _config())
        assert "Net growth must stay under" in fb
        fb2 = _gepa_length_budget_feedback("y" * 100, "", _config())
        assert "Net growth must stay under" in fb2
