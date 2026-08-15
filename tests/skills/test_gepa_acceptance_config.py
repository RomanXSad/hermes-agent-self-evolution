"""Regression tests for the GEPA acceptance/eval configuration (t_efc5a4be).

Root cause (t_c6854d26, pipeline-verification run 20260807_120902): GEPA
proposed 6 real rewrites and rejected all 6 — the 4th consecutive zero-diff
was structurally guaranteed by config, not skill quality:

  1. acceptance minibatches came from the TRAINSET while selection/deploy
     target the valset/holdout (misaligned — the gmail-monitor lesson);
  2. 3-example minibatch sums had a noise floor of ~0.108, at/above 3 of
     the 6 raw rejection margins (0.012/0.10/0.12);
  3. the 180s GEPA time budget was the binding constraint — the stopper
     fired before candidates could be evaluated on the valset;
  4. 4/6 candidates were 52-83% over the +50% growth cap — undeployable
     by design, yet each burned reflection + evaluation budget;
  5. the verbosity penalty was a constant -0.300 on every output (see
     tests/skills/test_fitness_metric.py);
  6. sub-noise-floor "improvements" could ship as real gains.

These tests pin the fix: budget 300s (with a wall-time bound under the
590s in-process watchdog), minibatch 12 (the full valset; raised from 5 in
t_25833986 after a 5-example minibatch accepted a candidate that regressed
on the n=13 deploy gate) sampled from the valset, the over-cap proposer
(repair-once-then-reject BEFORE rollout eval), and the paired 1-sigma
noise-aware acceptance gate (relaxed from 2.0 to 1.0 in t_20b37b5c; see
TestNoiseAwareAcceptance for the relaxation rationale).
"""

import types

import pytest

from evolution.skills.evolve_skill import (
    ACCEPTANCE_SIGMA_MULTIPLE,
    DEFAULT_GEPA_MINIBATCH_SIZE,
    DEFAULT_GEPA_TIME_BUDGET_SECONDS,
    GEPA_ACCEPTANCE_MINIBATCH_SOURCE,
    GEPA_HOLDOUT_PHASE_SECONDS,
    GEPA_REPORT_PHASE_SECONDS,
    GEPA_STOPPER_OVERSHOOT_SECONDS,
    GEPA_TIME_BUDGET_RESERVE_SECONDS,
    METRIC_NOISE_SIGMA,
    AcceptanceMarginRecorder,
    OverCapProposalRejected,
    SizeCappedInstructionProposer,
    acceptance_config_dict,
    noise_aware_acceptance,
)


# ── Change 3: the 300s budget stays inside the 590s watchdog ─────────────

class TestGepaTimeBudget:
    def test_default_budget_raised_to_300(self):
        # 180s was the binding constraint (4th consecutive zero-diff).
        assert DEFAULT_GEPA_TIME_BUDGET_SECONDS == 300

    def test_wall_time_bound_under_watchdog(self):
        # budget + stopper overshoot (fires only BETWEEN iterations) +
        # parallel cold holdout + validate/report must stay under the 590s
        # in-process watchdog (max_budget 600 - WATCHDOG_LEAD 10), so the
        # t_e94c1411 timeout guarantee is preserved.
        worst_case = (
            DEFAULT_GEPA_TIME_BUDGET_SECONDS
            + GEPA_STOPPER_OVERSHOOT_SECONDS
            + GEPA_HOLDOUT_PHASE_SECONDS
            + GEPA_REPORT_PHASE_SECONDS
        )
        assert worst_case < 590
        # And the reserve assumption still holds against a 600s wrapper:
        assert DEFAULT_GEPA_TIME_BUDGET_SECONDS + GEPA_TIME_BUDGET_RESERVE_SECONDS <= 600


# ── Changes 1+2: valset minibatches, size 12 (full valset) ──────────────

class TestMinibatchConfig:
    def test_minibatch_size_is_full_valset(self):
        # t_25833986: 5-example minibatches accepted candidates that regressed
        # on the n=13 deploy gate (short-form-video 20260816_001107); the
        # minibatch now covers the FULL 12-example valset (25/12/13 dataset).
        assert DEFAULT_GEPA_MINIBATCH_SIZE == 12

    def test_acceptance_minibatches_from_valset(self):
        assert GEPA_ACCEPTANCE_MINIBATCH_SOURCE == "valset"

    def test_config_recorded_in_metrics(self):
        cfg = acceptance_config_dict()
        assert cfg["gepa_time_budget_seconds"] == 300
        assert cfg["gepa_minibatch_size"] == 12
        assert cfg["gepa_acceptance_minibatch_source"] == "valset"
        assert cfg["acceptance_noise_sigma"] == METRIC_NOISE_SIGMA
        assert cfg["acceptance_sigma_multiple"] == ACCEPTANCE_SIGMA_MULTIPLE
        assert cfg["verbosity_penalty_mode"] == "relative_smooth"


# ── Change 6: paired noise-aware acceptance (default 1-sigma) ─────────────

class TestNoiseAwareAcceptance:
    def test_default_sigma_multiple_relaxed_to_1(self):
        # t_20b37b5c requirement 2: the noise-aware gate default is relaxed from
        # 2.0 to 1.0 so sub-noise genuine gains (e.g. short-form-video mean_delta
        # 0.042 in the 6th +0.000 run) can clear the gate on the larger,
        # lower-variance valset (>=25/12/13). Previously margin 2*sigma/sqrt(5)
        # ~= 0.056 sat above the observed 0.042, rejecting every genuine rewrite.
        assert ACCEPTANCE_SIGMA_MULTIPLE == 1.0

    def test_short_form_video_magnitude_clears_relaxed_gate_on_larger_valset(self):
        # t_20b37b5c: on the enlarged valset (n=12), a candidate improving by a
        # genuine sub-noise gain (mean_delta 0.025, representative of the
        # short-form-video magnitude observed in the 6th +0.000 run) now clears
        # the 1-sigma floor margin (1.0*0.063/sqrt(12) ~= 0.018). This is exactly
        # the case that was wrongly rejected at the old 2-sigma gate (margin
        # ~0.036 > 0.025).
        n = 12  # enlarged valset size
        gate = noise_aware_acceptance(
            [0.50] * n, [0.525] * n,
            sigma_multiple=ACCEPTANCE_SIGMA_MULTIPLE,
        )
        assert gate["accepted"] is True
        assert gate["reason"] == "margin_above_noise_floor"

    def test_same_gain_still_rejected_at_old_2sigma(self):
        # Regression guard: the SAME 0.025 gain at n=12 would NOT have cleared
        # the pre-remediation 2-sigma gate (margin ~0.036 > 0.025) — proving the
        # relaxation is what unlocked it for sub-noise genuine improvements.
        n = 12
        gate = noise_aware_acceptance(
            [0.50] * n, [0.525] * n,
            sigma_multiple=2.0,
        )
        assert gate["accepted"] is False
        assert gate["margin"] == pytest.approx(2.0 * METRIC_NOISE_SIGMA / n ** 0.5)

    def test_clear_improvement_accepted(self):
        # mean delta 0.20 >> 2-sigma floor (~0.084 at n=5), median positive.
        gate = noise_aware_acceptance([0.5] * 5, [0.7] * 5)
        assert gate["accepted"] is True
        assert gate["reason"] == "margin_above_noise_floor"
        assert gate["mean_delta"] == pytest.approx(0.2)

    def test_sub_noise_floor_improvement_rejected(self):
        # mean delta 0.012 — one of the raw rejection margins from the
        # pipeline-verification run — is far below the noise floor and must
        # NOT flip the decision.
        gate = noise_aware_acceptance([0.50] * 5, [0.512] * 5)
        assert gate["accepted"] is False
        assert gate["reason"] == "below_noise_floor"

    def test_margin_scales_with_sqrt_n(self):
        gate3 = noise_aware_acceptance([0.5] * 3, [0.6] * 3)
        gate9 = noise_aware_acceptance([0.5] * 9, [0.6] * 9)
        assert gate9["margin"] < gate3["margin"]
        assert gate3["margin"] == pytest.approx(
            ACCEPTANCE_SIGMA_MULTIPLE * METRIC_NOISE_SIGMA / 3 ** 0.5
        )

    def test_single_outlier_cannot_carry_decision(self):
        # One huge delta, the rest negative: mean may clear the floor but
        # the median guard rejects.
        gate = noise_aware_acceptance(
            [0.5, 0.5, 0.5, 0.5, 0.5],
            [1.5, 0.3, 0.3, 0.3, 0.3],
        )
        assert gate["accepted"] is False
        assert gate["median_delta"] < 0

    def test_regression_rejected(self):
        gate = noise_aware_acceptance([0.6] * 5, [0.5] * 5)
        assert gate["accepted"] is False

    def test_no_scores_is_rejected_not_crash(self):
        gate = noise_aware_acceptance([], [])
        assert gate["accepted"] is False
        assert gate["reason"] == "no_scores"
        assert gate["margin"] is None

    def test_uses_paired_deltas(self):
        # High-variance per-example levels, consistent small pairing: the
        # gate reasons about deltas, not absolute levels.
        gate = noise_aware_acceptance(
            [0.1, 0.9, 0.2, 0.8, 0.3],
            [0.4, 1.2, 0.5, 1.1, 0.6],
        )
        assert gate["mean_delta"] == pytest.approx(0.3)
        assert gate["accepted"] is True


# ── Change 4: over-cap proposals are prevented BEFORE evaluation ─────────

def _config(max_prompt_growth=0.5, max_skill_size=10**9):
    return types.SimpleNamespace(
        max_prompt_growth=max_prompt_growth,
        max_skill_size=max_skill_size,
    )


class TestSizeCappedInstructionProposer:
    def test_under_cap_proposal_passes_through(self):
        baseline = "b" * 1000
        proposer = SizeCappedInstructionProposer(
            baseline, _config(), propose_fn=lambda c, d, names: {n: "x" * 1200 for n in names}
        )
        out = proposer({}, {"skill_body": [{"Inputs": {}}]}, ["skill_body"])
        assert out == {"skill_body": "x" * 1200}
        assert proposer.stats == {
            "proposals": 1, "under_cap": 1, "over_cap": 0, "repaired": 0, "rejected": 0,
        }

    def test_over_cap_proposal_is_repaired_once(self):
        baseline = "b" * 1000
        calls = []

        def propose(candidate, dataset, names):
            calls.append(len(dataset[names[0]]))
            # First call: 83% over cap (like run 20260807_120902). The repair
            # call sees one extra reflective record and returns under cap.
            size = 1834 if len(calls) == 1 else 1400
            return {n: "x" * size for n in names}

        proposer = SizeCappedInstructionProposer(baseline, _config(), propose_fn=propose)
        out = proposer({}, {"skill_body": [{"Inputs": {}, "Generated Outputs": "", "Feedback": ""}]},
                       ["skill_body"])
        assert out == {"skill_body": "x" * 1400}
        assert proposer.stats["over_cap"] == 1
        assert proposer.stats["repaired"] == 1
        assert proposer.stats["rejected"] == 0
        assert calls == [1, 2]  # repair appended exactly one violation record

    def test_repair_feedback_names_the_violation(self):
        baseline = "b" * 1000
        seen_feedback = []

        def propose(candidate, dataset, names):
            if len(dataset[names[0]]) > 1:
                seen_feedback.append(dataset[names[0]][-1]["Feedback"])
                return {n: "x" * 1400 for n in names}
            return {n: "x" * 1834 for n in names}

        proposer = SizeCappedInstructionProposer(baseline, _config(), propose_fn=propose)
        proposer({}, {"skill_body": [{"Inputs": {}}]}, ["skill_body"])
        assert seen_feedback, "repair call must receive the violation record"
        assert "growth cap" in seen_feedback[0]
        assert "+83.4%" in seen_feedback[0]  # exact measured overshoot

    def test_still_over_cap_after_repair_is_rejected(self):
        baseline = "b" * 1000
        proposer = SizeCappedInstructionProposer(
            baseline, _config(), propose_fn=lambda c, d, names: {n: "x" * 5000 for n in names}
        )
        with pytest.raises(OverCapProposalRejected):
            proposer({}, {"skill_body": [{"Inputs": {}}]}, ["skill_body"])
        assert proposer.stats["rejected"] == 1

    def test_rejection_aborts_before_any_evaluation(self):
        # GEPA's reflective proposer catches proposer exceptions and returns
        # None — the iteration ends with NO rollout evaluation. Simulate the
        # contract: the exception must propagate out of the proposer.
        baseline = "b" * 100
        proposer = SizeCappedInstructionProposer(
            baseline, _config(), propose_fn=lambda c, d, names: {n: "x" * 151 for n in names}
        )
        with pytest.raises(OverCapProposalRejected, match="growth cap"):
            proposer({}, {"skill_body": [{"Inputs": {}}]}, ["skill_body"])

    def test_absolute_size_cap_also_blocks(self):
        baseline = "b" * 100
        cfg = _config(max_prompt_growth=100.0, max_skill_size=120)  # growth ok, absolute tiny
        proposer = SizeCappedInstructionProposer(
            baseline, cfg, frontmatter="---\nname: x\n---\n",
            propose_fn=lambda c, d, names: {n: "x" * 200 for n in names},
        )
        with pytest.raises(OverCapProposalRejected):
            proposer({}, {"skill_body": [{"Inputs": {}}]}, ["skill_body"])


# ── Acceptance margin recorder (metrics.json evidence) ───────────────────

class TestAcceptanceMarginRecorder:
    def test_records_rejected_candidate_margins(self):
        rec = AcceptanceMarginRecorder()
        rec.on_candidate_rejected({
            "iteration": 2, "old_score": 1.44, "new_score": 1.452,
            "reason": "minibatch_not_improved",
        })
        rec.on_candidate_accepted({"iteration": 3, "new_candidate_idx": 4, "new_score": 1.6,
                                   "parent_ids": [0]})
        assert len(rec.candidates) == 2
        rejected = rec.candidates[0]
        assert rejected["accepted"] is False
        assert rejected["margin"] == pytest.approx(0.012)  # the noisy 0.012 case
        assert rejected["reason"] == "minibatch_not_improved"
        accepted = rec.candidates[1]
        assert accepted["accepted"] is True
        assert accepted["new_score"] == 1.6
