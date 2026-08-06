"""Regression tests for the hard size-cap veto (t_0106aca8 / esc-20260807-001948-42fa).

Root cause: task-orchestrator run 20260807_001947 produced a candidate whose
BODY grew only +11.9% — passing the growth gate unpenalized (soft cap +50%)
— yet the FULL reassembled artifact (frontmatter + body) measured
20,501/20,000 chars because the 18,656-char baseline already sat at 93% of
the hard cap. The size_limit gate rejected it AFTER the whole GEPA run
("constraints FAILED" with no actionable detail), the 3rd consecutive
failure, which escalated.

Fix (t_0106aca8): a hard size-cap veto (SIZE_CAP_PENALTY cliff) inside
gepa_penalty_deduction measures the FULL reassembled artifact via
reassemble_skill(frontmatter, candidate), so an over-cap candidate can never
win the Pareto front; the reflection feedback names the exact char overage;
and format_failed_constraints turns a bare "constraints FAILED" into
"size_limit: Size exceeded: 20501/20000 chars (501 over)".

These tests pin the exact escalation numbers so the veto cannot silently
regress.
"""

from pathlib import Path
from types import SimpleNamespace

from evolution.core.config import EvolutionConfig
from evolution.skills.evolve_skill import (
    SIZE_CAP_PENALTY,
    compactness_penalty,
    format_failed_constraints,
    gepa_penalty_deduction,
    size_cap_penalty,
    _gepa_length_budget_feedback,
)
from evolution.skills.skill_module import reassemble_skill

# Exact numbers from task-orchestrator run 20260807_001947.
# reassemble_skill renders f"---\n{fm}\n---\n\n{body}\n" — overhead is
# 11 chars beyond len(frontmatter) + len(body).
CAP = 20_000
FRONTMATTER_LEN = 3_189          # + 11 overhead = 3,200 frontmatter block
BASELINE_BODY_LEN = 15_456       # full baseline = 15,456 + 3,200 = 18,656 (93% of cap)
EVOLVED_BODY_LEN = 17_301        # +11.9% body growth -> full = 20,501 (501 over)
EXPECTED_FULL_BASELINE = 18_656
EXPECTED_FULL_EVOLVED = 20_501
EXPECTED_OVERAGE = 501

FRONTMATTER = "name: task-orchestrator\n" + "f" * (
    FRONTMATTER_LEN - len("name: task-orchestrator\n")
)
BASELINE_BODY = "b" * BASELINE_BODY_LEN
EVOLVED_BODY = "e" * EVOLVED_BODY_LEN


def _config() -> EvolutionConfig:
    # Explicit path: bare EvolutionConfig() auto-discovery raises
    # FileNotFoundError when ~/.hermes/hermes-agent is absent (same pattern
    # as test_length_budget_feedback.py).
    return EvolutionConfig(hermes_agent_path=Path("/tmp/hermes-agent"))


class TestSizeCapPenaltyCliff:
    def test_at_cap_is_zero(self):
        assert size_cap_penalty(CAP, CAP) == 0.0

    def test_one_over_cap_is_full_veto(self):
        assert size_cap_penalty(CAP + 1, CAP) == SIZE_CAP_PENALTY

    def test_under_cap_is_zero(self):
        assert size_cap_penalty(CAP - 1, CAP) == 0.0

    def test_disabled_cap_is_zero(self):
        assert size_cap_penalty(CAP + 9999, 0) == 0.0


class TestRun20260807Reproduction:
    """The exact previously failing scenario: near-cap baseline, small body
    growth that passes the growth gate but reassembles over the hard cap."""

    def test_fixture_reproduces_exact_sizes(self):
        assert len(reassemble_skill(FRONTMATTER, BASELINE_BODY)) == EXPECTED_FULL_BASELINE
        assert len(reassemble_skill(FRONTMATTER, EVOLVED_BODY)) == EXPECTED_FULL_EVOLVED

    def test_candidate_passes_growth_gate_unpenalized(self):
        # +11.9% body growth is far under the +50% soft cap: the compactness
        # term alone would NOT stop this candidate (the original bug).
        growth = (EVOLVED_BODY_LEN - BASELINE_BODY_LEN) / BASELINE_BODY_LEN
        assert growth < _config().max_prompt_growth
        assert compactness_penalty(
            EVOLVED_BODY_LEN, BASELINE_BODY_LEN,
            _config().max_prompt_growth,
            _config().compactness_weight,
            _config().compactness_ramp,
        ) == 0.0

    def test_veto_fires_on_full_reassembled_artifact(self):
        deduction = gepa_penalty_deduction(
            EVOLVED_BODY, BASELINE_BODY, _config(), n_val=1, frontmatter=FRONTMATTER,
        )
        # Marker-less filler -> section-anchor term is 0; growth gate passes
        # -> compactness term is 0. The ONLY deduction is the size-cap veto.
        assert deduction == SIZE_CAP_PENALTY

    def test_veto_normalized_by_n_val(self):
        # GEPA sums the metric over n_val examples; the veto is divided so the
        # summed cost equals the per-candidate cost exactly once (t_a9db0342).
        deduction = gepa_penalty_deduction(
            EVOLVED_BODY, BASELINE_BODY, _config(), n_val=2, frontmatter=FRONTMATTER,
        )
        assert deduction == SIZE_CAP_PENALTY / 2

    def test_legacy_path_without_frontmatter_unchanged(self):
        # frontmatter=None keeps all legacy callers/tests byte-identical:
        # the same over-cap candidate pays nothing (pre-fix behavior).
        deduction = gepa_penalty_deduction(
            EVOLVED_BODY, BASELINE_BODY, _config(), n_val=1, frontmatter=None,
        )
        assert deduction == 0.0

    def test_under_cap_candidate_pays_nothing(self):
        under_body = "u" * (BASELINE_BODY_LEN)  # same size as baseline
        deduction = gepa_penalty_deduction(
            under_body, BASELINE_BODY, _config(), n_val=1, frontmatter=FRONTMATTER,
        )
        assert deduction == 0.0


class TestActionableFeedback:
    def test_reflection_feedback_names_exact_overage(self):
        feedback = _gepa_length_budget_feedback(
            EVOLVED_BODY, BASELINE_BODY, _config(), frontmatter=FRONTMATTER,
        )
        assert f"{EXPECTED_FULL_EVOLVED:,} chars" in feedback
        assert f"{EXPECTED_OVERAGE:,} OVER the hard {CAP:,}-char size cap" in feedback
        assert f"at least {EXPECTED_OVERAGE:,} chars" in feedback

    def test_feedback_under_cap_reports_headroom(self):
        feedback = _gepa_length_budget_feedback(
            BASELINE_BODY, BASELINE_BODY, _config(), frontmatter=FRONTMATTER,
        )
        assert f"{EXPECTED_FULL_BASELINE:,}/{CAP:,} chars" in feedback
        assert "headroom" in feedback

    def test_format_failed_constraints_is_actionable(self):
        results = [
            SimpleNamespace(passed=True, constraint_name="growth_limit", message="ok"),
            SimpleNamespace(
                passed=False,
                constraint_name="size_limit",
                message=f"Size exceeded: {EXPECTED_FULL_EVOLVED}/{CAP} chars ({EXPECTED_OVERAGE} over)",
            ),
        ]
        reason = format_failed_constraints(results)
        assert reason == (
            f"size_limit: Size exceeded: {EXPECTED_FULL_EVOLVED}/{CAP} "
            f"chars ({EXPECTED_OVERAGE} over)"
        )
        assert "growth_limit" not in reason

    def test_format_failed_constraints_empty_when_all_pass(self):
        results = [
            SimpleNamespace(passed=True, constraint_name="size_limit", message="ok"),
        ]
        assert format_failed_constraints(results) == ""
