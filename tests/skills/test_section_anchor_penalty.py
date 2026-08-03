"""Tests for the section-coverage anchor penalty (design C2, t_ad534cdc).

Root cause it guards (t_d4123480): GEPA's semantic metric only scores
OUTPUT similarity, so a candidate that silently drops a whole skill section
(gmail-monitor's "Send an email" / gmail-send.py section) can still score
well whenever the valset has no examples exercising that section — GEPA's
best candidate dropped the send-email section and the zero-diff baseline
replay followed (has_diff=0, 30/30 holdout cache hits).

The anchor penalty makes section deletion measurable: each baseline section
whose capability is absent from the candidate costs `weight`, capped at
`max_penalty`. Matching is CONTENT-anchored (script names, paths, backtick
identifiers) — a legitimate restructure that rewords headers but keeps the
capability is NOT penalized (verified t_ad534cdc run 3: 6/17 GEPA
candidates beat baseline on raw embedding score but exact-header matching
vetoed all of them with the max 0.25 penalty). Sections without any
extractable content markers are free by definition (a rename is
indistinguishable from deletion; t_58d11de6 reconciled the implementation
with this intent).
"""

import pytest

from evolution.skills.evolve_skill import section_anchor_penalty
from evolution.core.config import EvolutionConfig

# gmail-monitor baseline body (abridged but header-accurate): the
# "### Send an email" section is the one GEPA dropped in t_d4123480.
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


class TestSectionAnchorPenalty:
    def test_missing_section_gets_penalty(self):
        # Candidate removes the gmail-send.py capability everywhere (Files
        # table + usage block); the "### Send an email" header text remains,
        # but all of the section's content markers are gone — capability
        # deletion is penalized even when a similar header survives
        # (t_58d11de6: the header must not mask marker loss).
        candidate = BASELINE_BODY.replace("gmail-send.py", "gmail-relay.py")
        penalty = section_anchor_penalty(BASELINE_BODY, candidate, weight=0.05)
        # gmail-send.py vanished entirely -> the Send section's content
        # markers are gone -> 1 missing section * 0.05 = 0.05
        assert penalty == pytest.approx(0.05)
        assert 0.0 < penalty <= 0.25

    def test_reworded_headers_are_free(self):
        # GEPA legitimately rewords/restructures headers (t_ad534cdc run 3:
        # every candidate reworded headers and was vetoed by exact-header
        # matching despite 6/17 beating baseline raw). Content markers
        # (gmail-send.py etc.) still present -> no penalty. Marker-less
        # container headers ("## Usage") are also free: a rename is
        # indistinguishable from deletion, so nothing is anchored
        # (t_58d11de6).
        candidate = BASELINE_BODY.replace(
            "### Send an email", "## Sending Emails (Secondary)"
        ).replace("## Usage", "## How to Use the Scripts")
        assert section_anchor_penalty(BASELINE_BODY, candidate, weight=0.05) == 0.0

    def test_all_sections_present_is_free(self):
        # Same headers, different body content -> no penalty
        candidate = BASELINE_BODY.replace(
            "Monitor Gmail inbox for confirmation/verification emails",
            "Scan the Gmail inbox for signup confirmation messages",
        )
        assert section_anchor_penalty(BASELINE_BODY, candidate, weight=0.05) == 0.0
        # Identical body -> no penalty
        assert section_anchor_penalty(BASELINE_BODY, BASELINE_BODY, weight=0.05) == 0.0

    def test_penalty_is_capped(self):
        # Every marker-bearing section dropped: 3 * 0.05 = 0.15. (The
        # fixture has 6 sections but only 3 carry extractable content
        # markers — marker-less sections are never penalized, so the max is
        # 0.15, not 0.25; t_58d11de6.)
        assert section_anchor_penalty(
            BASELINE_BODY, "# totally different\nno headers at all\n",
            weight=0.05, max_penalty=0.25,
        ) == pytest.approx(0.15)

    def test_zero_weight_disables_guard(self):
        # Backward compat: weight=0 restores pre-C2 behavior
        candidate = BASELINE_BODY.replace("gmail-send.py", "gmail-relay.py")
        assert section_anchor_penalty(
            BASELINE_BODY, candidate, weight=0.0
        ) == 0.0

    def test_degenerate_inputs_never_penalize(self):
        assert section_anchor_penalty("", "", weight=0.05) == 0.0
        assert section_anchor_penalty("## Only Header", "", weight=0.05) == 0.0
        # Baseline with no section headers -> nothing to anchor
        assert section_anchor_penalty("plain text body", "other text", weight=0.05) == 0.0

    def test_config_default_enables_guard(self):
        config = EvolutionConfig(hermes_agent_path=__import__("pathlib").Path("/tmp/hermes-agent"))
        assert config.section_anchor_weight == 0.05
        assert config.section_anchor_max_penalty == 0.25
