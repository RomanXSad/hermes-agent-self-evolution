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

# web-research recurrence exact numbers (t_25acb352, 2026-08-06): the
# second consecutive growth_limit failure. GEPA's best candidate grew the
# body 11273 -> 17572 (+55.9%) for a +0.024 average raw gain (summed +0.54
# over the 23-example valset); the then-landed penalty (0.15 total-growth =
# 0.084, /23 = 0.0037 per example) was ~6.5x below the summed gain, so GEPA
# selected it internally and the gate rejected it. The strengthened penalty
# must reject this exact candidate on the objective basis.
AUG6_BASELINE_BODY_LEN = 11273
AUG6_BLOATED_BODY_LEN = 17572
AUG6_N_VAL = 23
AUG6_RAW_GAIN_AVG = 0.024  # measured by the harness waiver check
AUG6_RAW_GAIN_SUMMED = AUG6_N_VAL * AUG6_RAW_GAIN_AVG  # 0.552


class TestCompactnessPenalty:
    def test_bloated_candidate_gets_material_penalty(self):
        # gmail-monitor numbers: growth = 7044/2719 = 2.591 (+259.1%)
        penalty = compactness_penalty(
            BLOATED_BODY_LEN, BASELINE_BODY_LEN,
            max_growth=0.5, weight=0.6, ramp=20.0,
        )
        # +259% bloat hits the 1.0 cap under the strengthened ramp (was 0.389
        # at weight 0.15) — the strongest possible internal signal.
        assert penalty > 0.3
        assert penalty <= 1.0

    def test_web_research_bloat_is_rejected_internally(self):
        # The exact failed candidate (t_58d11de6): +56.5% growth must cost
        # MORE than the +0.011 raw score GEPA gained from the added content,
        # so the optimizer rejects it instead of handing it to the gate.
        penalty = compactness_penalty(
            WEB_BLOATED_BODY_LEN, WEB_BASELINE_BODY_LEN,
            max_growth=0.5, weight=0.6, ramp=20.0,
        )
        # 0.6 * 0.5646 * (1 + 20*0.0646) ≈ 0.778 — ~70x the raw gain
        assert penalty > 0.05
        assert penalty > WEB_RAW_GAIN
        assert penalty <= 1.0

    def test_aug6_bloat_is_rejected_on_objective_basis(self):
        # t_25acb352 headline: the Aug 6 candidate (11273 -> 17572, +55.9%)
        # must lose GEPA's internal objective. GEPA AVERAGES per-example
        # scores over the valset (Pareto) and SUMS them over acceptance
        # minibatches — both reduce to comparing the per-example penalty
        # (penalty / n_val) against the per-example raw gain (+0.024). The
        # strengthened penalty must beat the gain on BOTH bases:
        #   per-example: 0.729/23 = 0.0317 > 0.024  ✓
        #   summed:      0.729 > 0.552              ✓
        penalty = compactness_penalty(
            AUG6_BLOATED_BODY_LEN, AUG6_BASELINE_BODY_LEN,
            max_growth=0.5, weight=0.6, ramp=20.0,
        )
        # 0.6 * 0.5588 * (1 + 20*0.0588) ≈ 0.729
        assert penalty == pytest.approx(0.729, abs=0.01)
        # per-example basis beats the observed +0.024/example gain
        assert penalty / AUG6_N_VAL > AUG6_RAW_GAIN_AVG
        # summed basis beats the +0.552 summed valset gain
        assert penalty > AUG6_RAW_GAIN_SUMMED
        assert penalty <= 1.0

    def test_ramp_is_superlinear_past_soft_cap(self):
        # The penalty must rise STEEPER than linear once the cap is crossed
        # (t_25acb352): the marginal cost of each extra point of growth past
        # +50% grows with the excess, so the +50-60% failure band is priced
        # far above the old flat 0.15 slope (0.09 at +60%).
        at_51 = compactness_penalty(
            int(BASELINE_BODY_LEN * 1.51), BASELINE_BODY_LEN,
            max_growth=0.5, weight=0.6, ramp=20.0,
        )
        at_56 = compactness_penalty(
            int(BASELINE_BODY_LEN * 1.56), BASELINE_BODY_LEN,
            max_growth=0.5, weight=0.6, ramp=20.0,
        )
        # +56% must cost substantially more than +51% (superlinear, not flat)
        assert at_56 > at_51 * 1.5
        # every over-cap point in the failure band is materially penalized
        for growth in (0.51, 0.53, 0.55, 0.56, 0.58):
            p = compactness_penalty(
                int(BASELINE_BODY_LEN * (1 + growth)), BASELINE_BODY_LEN,
                max_growth=0.5, weight=0.6, ramp=20.0,
            )
            assert p > 0.3, f"growth {growth} should be heavily penalized, got {p}"
        # sub-cap growth stays free
        assert compactness_penalty(
            int(BASELINE_BODY_LEN * 1.5), BASELINE_BODY_LEN,
            max_growth=0.5, weight=0.6, ramp=20.0,
        ) == 0.0

    def test_growth_at_or_under_soft_cap_is_free(self):
        # +50% growth is exactly the soft cap boundary — no penalty
        candidate_len = int(BASELINE_BODY_LEN * 1.5)
        assert compactness_penalty(
            candidate_len, BASELINE_BODY_LEN, max_growth=0.5, weight=0.6
        ) == 0.0
        # +49% growth (under the cap) is also free
        assert compactness_penalty(
            int(BASELINE_BODY_LEN * 1.49), BASELINE_BODY_LEN, max_growth=0.5, weight=0.6
        ) == 0.0
        # shrinkage and no-growth are never penalized
        assert compactness_penalty(
            BASELINE_BODY_LEN // 2, BASELINE_BODY_LEN, max_growth=0.5, weight=0.6
        ) == 0.0
        assert compactness_penalty(
            BASELINE_BODY_LEN, BASELINE_BODY_LEN, max_growth=0.5, weight=0.6
        ) == 0.0

    def test_zero_weight_disables_penalty(self):
        # Backward compat: compactness_weight=0 restores pre-fix behavior
        assert compactness_penalty(
            BLOATED_BODY_LEN, BASELINE_BODY_LEN, max_growth=0.5, weight=0.0
        ) == 0.0

    def test_degenerate_inputs_never_penalize(self):
        assert compactness_penalty(0, 0, max_growth=0.5, weight=0.6) == 0.0
        assert compactness_penalty(100, 0, max_growth=0.5, weight=0.6) == 0.0

    def test_config_default_enables_penalty(self):
        # The strengthened penalty ships enabled by default (weight 0.6 +
        # superlinear ramp 20.0 — t_25acb352 raises the t_58d11de6 weight of
        # 0.15 after the Aug 6 recurrence), not opt-in.
        config = EvolutionConfig(hermes_agent_path=__import__("pathlib").Path("/tmp/hermes-agent"))
        assert config.compactness_weight == 0.6
        assert config.compactness_ramp == 20.0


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
