"""Regression tests for the GEPA compactness penalty (esc-20260803-041142-7c0d).

Root cause: gmail-monitor's 'constraints FAILED' was a healthy growth_limit
guardrail rejection of GEPA's bloated evolved variant (+259.3% body growth,
2719 -> 9763 chars, over both the +50% soft cap and the +100% hard cap).
Secondary cause: the GEPA objective had no compactness pressure, so the
optimizer happily proposed bloated bodies that the gate rejected after the
whole run. The fix adds a growth-based penalty to the GEPA metric.

These tests pin the penalty math to the exact escalation numbers and verify
the wiring: SkillModule.forward exposes the live candidate body on the
prediction so the metric can measure growth in the main eval path
(metric(example, prediction) — no trace available there).
"""

import json

import dspy
import pytest

from evolution.skills.evolve_skill import compactness_penalty
from evolution.skills.skill_module import SkillModule
from evolution.core.config import EvolutionConfig

# gmail-monitor escalation exact numbers (esc-20260803-041142-7c0d)
BASELINE_BODY_LEN = 2719
BLOATED_BODY_LEN = 9763  # +259.3% growth — tripped the hard cap

# web-research bloat exact numbers (t_58d11de6, 2026-08-04): GEPA's best
# candidate grew the body 9901 -> 15493 (+56.5%) for a raw valset gain of
# only +0.0111; the excess-based penalty (0.06 x 0.065 = 0.0039) could not
# counter it, so the optimizer selected bloat the gate then rejected.
WEB_BASELINE_BODY_LEN = 9901
WEB_BLOATED_BODY_LEN = 15493
WEB_RAW_GAIN = 0.0111  # measured in repro3_incentives.py


class TestCompactnessPenalty:
    def test_bloated_candidate_gets_material_penalty(self):
        # gmail-monitor numbers: growth = 7044/2719 = 2.591 (+259.1%)
        penalty = compactness_penalty(
            BLOATED_BODY_LEN, BASELINE_BODY_LEN,
            max_growth=0.5, weight=0.15,
        )
        # total-growth basis: 0.15 * 2.591 ≈ 0.389 (was 0.15 * 2.091 ≈ 0.314)
        assert penalty > 0.3
        assert penalty <= 1.0

    def test_web_research_bloat_is_rejected_internally(self):
        # The exact failed candidate (t_58d11de6): +56.5% growth must cost
        # MORE than the +0.011 raw score GEPA gained from the added content,
        # so the optimizer rejects it instead of handing it to the gate.
        penalty = compactness_penalty(
            WEB_BLOATED_BODY_LEN, WEB_BASELINE_BODY_LEN,
            max_growth=0.5, weight=0.15,
        )
        # 0.15 * 0.5646 ≈ 0.0847 — ~8x the raw gain
        assert penalty > 0.05
        assert penalty > WEB_RAW_GAIN
        assert penalty <= 1.0

    def test_moderate_growth_over_soft_cap_gets_material_penalty(self):
        # +60% growth (just over the +50% soft cap): total-growth basis makes
        # even moderate overshoot materially costly (0.15 * 0.6 = 0.09) so
        # GEPA does not treat the soft cap as a free ride. This supersedes the
        # pre-fix "mild nudge, not a veto" behavior (excess-based 0.015 at
        # weight 0.15 / 0.006 at C3's 0.06) that the web-research +56.5%
        # failure exploited (t_58d11de6).
        candidate_len = int(BASELINE_BODY_LEN * 1.6)
        penalty = compactness_penalty(
            candidate_len, BASELINE_BODY_LEN,
            max_growth=0.5, weight=0.15,
        )
        assert 0.05 <= penalty < 0.15

    def test_growth_at_or_under_soft_cap_is_free(self):
        # +50% growth is exactly the soft cap boundary — no penalty
        candidate_len = int(BASELINE_BODY_LEN * 1.5)
        assert compactness_penalty(
            candidate_len, BASELINE_BODY_LEN, max_growth=0.5, weight=0.15
        ) == 0.0
        # +49% growth (under the cap) is also free
        assert compactness_penalty(
            int(BASELINE_BODY_LEN * 1.49), BASELINE_BODY_LEN, max_growth=0.5, weight=0.15
        ) == 0.0
        # shrinkage and no-growth are never penalized
        assert compactness_penalty(
            BASELINE_BODY_LEN // 2, BASELINE_BODY_LEN, max_growth=0.5, weight=0.15
        ) == 0.0
        assert compactness_penalty(
            BASELINE_BODY_LEN, BASELINE_BODY_LEN, max_growth=0.5, weight=0.15
        ) == 0.0

    def test_zero_weight_disables_penalty(self):
        # Backward compat: compactness_weight=0 restores pre-fix behavior
        assert compactness_penalty(
            BLOATED_BODY_LEN, BASELINE_BODY_LEN, max_growth=0.5, weight=0.0
        ) == 0.0

    def test_degenerate_inputs_never_penalize(self):
        assert compactness_penalty(0, 0, max_growth=0.5, weight=0.15) == 0.0
        assert compactness_penalty(100, 0, max_growth=0.5, weight=0.15) == 0.0

    def test_config_default_enables_penalty(self):
        # The fix ships enabled by default (0.15, total-growth basis —
        # t_58d11de6 restores the weight C3 had softened to 0.06 and changes
        # the penalty basis so the +50-100% band is no longer free), not
        # opt-in.
        config = EvolutionConfig(hermes_agent_path=__import__("pathlib").Path("/tmp/hermes-agent"))
        assert config.compactness_weight == 0.15


class FakeLM(dspy.LM):
    """Deterministic JSON-returning LM so SkillModule.forward runs headless."""

    def __init__(self):
        super().__init__("mock", api_base="http://localhost:1", api_key="x", model_type="chat")

    def __call__(self, *args, **kwargs):  # noqa: D102 - mock LM ignores real call shape
        return [json.dumps({"reasoning": "mock reasoning", "output": "mock output"})]


class TestSkillBodyExposedToMetric:
    def test_forward_attaches_current_body_to_prediction(self):
        dspy.configure(lm=FakeLM())
        body = "You are a focused skill. Do X concisely."
        module = SkillModule(body)
        pred = module(task_input="do the thing")
        # The metric receives this exact prediction in GEPA's main eval path
        # (metric(example, prediction)); the live body must ride on it.
        assert getattr(pred, "skill_text", "") == body
        assert pred.output  # normal output still intact
