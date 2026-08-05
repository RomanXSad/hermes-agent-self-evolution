"""Regression tests for the GEPA penalty /n_val normalization (t_a9db0342).

Root cause (t_1d0b23de, verified in t_99b92a64): three consecutive
gmail-monitor evolution runs (incl. 20260805_120220) were byte-identical
no-ops — GEPA proposed 17 candidates and rejected ALL of them. 16/17 grew
past the +50% soft cap and were vetoed by the compactness penalty, which
was applied RAW per example inside gepa_metric while GEPA SUMS the metric
over its valset/subsample (2-3 examples on subsamples, the full valset on
full evals). A per-CANDIDATE penalty applied per-example is multiplied by
n_val, so any over-cap candidate was vetoed regardless of raw quality. The
only sub-cap candidate (cand 9, +36.7%, penalty 0) tied baseline within
0.044 — confirming the penalty, not candidate quality, was doing the
vetoing.

Fix: gepa_penalty_deduction divides BOTH the compactness penalty and the
section-anchor penalty by n_val (the section-anchor term already had this
normalization from t_ad534cdc; the compactness term was the same bug class
left unfixed). The summed cost over n_val examples now equals the
per-candidate cost exactly once — weight*growth total — which is the design
intent documented in compactness_penalty ("gmail-monitor +259% case stays
at 0.15 * 2.59 = 0.389 (< 1.0)") and in config.compactness_weight.

These tests replay the exact candidate numbers from run 20260805_120220 and
escalation esc-20260803-041142-7c0d, and pin the invariant
``n_val * per_example_deduction == compact + anchor`` across subsample and
full-valset sizes.
"""

import pytest
from pathlib import Path

from evolution.core.config import EvolutionConfig
from evolution.core.constraints import ConstraintValidator
from evolution.skills.evolve_skill import (
    compactness_penalty,
    gepa_penalty_deduction,
)

# gmail-monitor run 20260805_120220 exact numbers (metrics.json + t_1d0b23de)
BASELINE_BODY_LEN = 2717
CAND1_GROWTH = 0.958   # candidate 1: +95.8% — the over-cap replay target
CAND9_GROWTH = 0.367   # candidate 9: +36.7% — the only sub-cap proposal
# esc-20260803-041142-7c0d exact bloat: 2719 -> 9763 chars (+259.3%)
ESC_BASELINE_BODY_LEN = 2719
ESC_BLOATED_BODY_LEN = 9763

SOFT_CAP = 0.5
WEIGHT = 0.15

# gmail-monitor baseline body (abridged but header/marker-accurate, from
# test_section_anchor_penalty.py): "gmail-send.py" is the content marker of
# the "### Send an email" section GEPA dropped in t_d4123480.
BASELINE_BODY = """# Gmail Monitor

Monitor Gmail inbox for confirmation/verification emails during account registration flows.

## Files

| File | Purpose |
|------|---------|
| `~/.hermes/scripts/gmail-monitor.py` | Scan inbox for verification emails |
| `~/.hermes/scripts/gmail-send.py` | Send emails via Gmail API |
| `~/.hermes/scripts/gmail-auth.py` | Initial OAuth setup (run once) |

## Usage

### Check for confirmation emails (last 7 days)
```bash
python3 ~/.hermes/scripts/gmail-monitor.py
```

### Send an email
```bash
python3 ~/.hermes/scripts/gmail-send.py
```

## Output

"""


def _config():
    return EvolutionConfig(hermes_agent_path=Path("/tmp/hermes-agent"))


def _len_body(n: int) -> str:
    """Length-exact body with no markdown sections — isolates the compactness
    term (section_anchor_penalty returns 0 when there are no headers)."""
    return "x" * n


class TestGepaPenaltyNormalization:
    def test_subcap_candidate_penalty_is_zero_for_any_n_val(self):
        # cand 9 replay: +36.7% growth is under the +50% soft cap -> the
        # deduction must be 0 per example AND 0 summed, on any subsample size
        # (this candidate was the control in t_1d0b23de: penalty 0, gap 0.044).
        candidate = _len_body(int(BASELINE_BODY_LEN * (1 + CAND9_GROWTH)))
        baseline = _len_body(BASELINE_BODY_LEN)
        assert compactness_penalty(
            len(candidate), len(baseline), SOFT_CAP, WEIGHT
        ) == 0.0
        for n_val in (1, 2, 3, 8, 23):
            assert gepa_penalty_deduction(
                candidate, baseline, _config(), n_val
            ) == 0.0

    def test_overcap_candidate_survives_subsample_when_gain_exceeds_penalty(self):
        # cand 1 replay (+95.8%): compact = 0.15 * 0.958 = 0.1437 per
        # CANDIDATE. On a 2-example subsample the pre-fix code subtracted
        # 0.1437 PER example -> 0.287 summed (the observed ~0.29-0.43
        # rejection gaps); the fixed code subtracts 0.1437 total, so a
        # candidate with a +0.20 summed raw gain survives (0.20 > 0.1437)
        # where pre-fix it was auto-vetoed (0.20 < 0.287).
        candidate = _len_body(int(BASELINE_BODY_LEN * (1 + CAND1_GROWTH)))
        baseline = _len_body(BASELINE_BODY_LEN)
        n_val = 2
        raw_gain_summed = 0.20

        per_example = gepa_penalty_deduction(candidate, baseline, _config(), n_val)
        summed_post_fix = n_val * per_example
        # Post-fix: summed penalty == the per-candidate cost exactly once
        assert summed_post_fix == pytest.approx(
            compactness_penalty(len(candidate), len(baseline), SOFT_CAP, WEIGHT)
        )
        # Post-fix: the candidate survives when the summed raw gain beats it
        assert summed_post_fix < raw_gain_summed
        # Pre-fix (raw per-example): the same candidate was auto-vetoed
        pre_fix_summed = compactness_penalty(
            len(candidate), len(baseline), SOFT_CAP, WEIGHT
        ) * n_val
        assert pre_fix_summed > raw_gain_summed

    def test_invariant_n_val_times_deduction_equals_candidate_cost(self):
        # For ANY valset size, the summed deduction over n_val examples must
        # equal the per-candidate cost exactly once — this is what keeps the
        # full-valset behavior identical to the documented design intent
        # (weight*growth total), not weight*growth*n_val.
        candidate = _len_body(int(BASELINE_BODY_LEN * (1 + CAND1_GROWTH)))
        baseline = _len_body(BASELINE_BODY_LEN)
        expected = compactness_penalty(
            len(candidate), len(baseline), SOFT_CAP, WEIGHT
        )
        for n_val in (1, 2, 3, 5, 8, 14, 23, 100):
            summed = n_val * gepa_penalty_deduction(
                candidate, baseline, _config(), n_val
            )
            assert summed == pytest.approx(expected)

    def test_bloat_penalty_stays_punitive_after_normalization(self):
        # esc-20260803-041142-7c0d replay (+259.3%, 2719 -> 9763): the summed
        # penalty over the FULL valset must still be ~0.389 (weight*growth =
        # 0.15 * 2.591 = 0.389 < 1.0), NOT 0.389 * n_val — the normalization
        # weakens the per-example term but the full-valset sum is unchanged
        # from the design intent, so bloat stays materially costly (and the
        # hard growth_limit gate below remains the final arbiter).
        baseline = _len_body(ESC_BASELINE_BODY_LEN)
        bloat = _len_body(ESC_BLOATED_BODY_LEN)
        expected = compactness_penalty(
            len(bloat), len(baseline), SOFT_CAP, WEIGHT
        )
        assert expected == pytest.approx(0.389, abs=0.005)
        assert expected <= 1.0
        for n_val in (2, 3, 8, 23):
            summed = n_val * gepa_penalty_deduction(
                bloat, baseline, _config(), n_val
            )
            assert summed == pytest.approx(expected)
            assert summed > 0.3  # punitive on any eval size

    def test_bloat_still_rejected_by_growth_gate(self):
        # The growth_limit constraint is the hard backstop and is unchanged by
        # this fix: the exact escalation numbers (+259.3% > +100% hard cap)
        # must be rejected even when a material improvement waiver applies.
        validator = ConstraintValidator(_config())
        result = validator._check_growth(
            "x" * ESC_BLOATED_BODY_LEN,
            "x" * ESC_BASELINE_BODY_LEN,
            "skill",
            improvement=0.05,
        )
        assert not result.passed
        assert "hard cap" in result.message

    def test_section_anchor_shares_the_divisor(self):
        # A candidate that BOTH drops the gmail-send.py section (anchor 0.05)
        # and grows +95.8% (compact 0.1437) pays (0.05 + 0.1437)/n_val per
        # example — the two per-candidate costs sum to 0.1937 exactly once
        # over any valset size, not once each per example. (The abridged
        # fixture body is padded to the real 2717-char baseline length so the
        # growth ratio matches run 20260805_120220's candidate 1.)
        baseline_body = BASELINE_BODY + (
            "z" * (BASELINE_BODY_LEN - len(BASELINE_BODY))
        )
        candidate = baseline_body.replace(
            "gmail-send.py", "gmail-relay.py"
        ) + ("y" * int(BASELINE_BODY_LEN * CAND1_GROWTH))
        expected = 0.05 + compactness_penalty(
            len(candidate), len(baseline_body), SOFT_CAP, WEIGHT
        )
        assert expected == pytest.approx(0.05 + 0.1437, abs=0.005)
        for n_val in (2, 3, 8):
            summed = n_val * gepa_penalty_deduction(
                candidate, baseline_body, _config(), n_val
            )
            assert summed == pytest.approx(expected)
