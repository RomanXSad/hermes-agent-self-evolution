"""Evolve a Hermes Agent skill using DSPy + GEPA.

Usage:
    python -m evolution.skills.evolve_skill --skill github-code-review --iterations 10
    python -m evolution.skills.evolve_skill --skill arxiv --eval-source golden --dataset datasets/skills/arxiv/
"""

import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from datetime import datetime
from typing import Optional

import click
import dspy
from litellm.exceptions import (
    APIConnectionError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout as LiteLLMTimeout,
)
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from evolution.core.config import EvolutionConfig, get_hermes_agent_path
from evolution.core.dataset_builder import SyntheticDatasetBuilder, EvalDataset, GoldenDatasetLoader
from evolution.core.errors import (
    EXIT_EMFILE,
    EXIT_GENERIC,
    EMFILE_HINT,
    classify_error,
    is_emfile,
)
from evolution.core.external_importers import build_dataset_from_external
from evolution.core.fitness import (
    FitnessMetricError,
    current_metric_id,
    metric_cache_component,
    skill_fitness_metric,
    LLMJudge,
    FitnessScore,
)
from evolution.core.constraints import ConstraintValidator
from evolution.skills.skill_module import (
    SkillModule,
    load_skill,
    find_skill,
    reassemble_skill,
)

console = Console()


def run_holdout_evaluation(
    baseline_module,
    optimized_module,
    holdout_examples,
    metric,
    lm=None,
    samples: int = 3,
) -> tuple[list[float], list[float]]:
    """Score baseline vs evolved module on the holdout set.

    Multi-sample aggregation: each example is scored ``samples`` times and the
    median is used (smooths LLM stochasticity). ``lm`` is applied via
    dspy.context when provided (real LLM runs); None is for tests/fake modules.
    Returns (baseline_scores, evolved_scores) — one median score per example.
    """
    baseline_scores = []
    evolved_scores = []
    for ex in holdout_examples:
        ex_baseline_scores = []
        ex_evolved_scores = []
        for _ in range(samples):
            # Fresh context manager per iteration: _GeneratorContextManager is
            # one-shot (its __enter__ deletes self.args in Python >=3.14), so
            # reusing a single `cm` across `with` blocks raises AttributeError.
            cm = dspy.context(lm=lm) if lm is not None else nullcontext()
            with cm:
                baseline_pred = baseline_module(task_input=ex.task_input)
                ex_baseline_scores.append(metric(ex, baseline_pred))

                evolved_pred = optimized_module(task_input=ex.task_input)
                ex_evolved_scores.append(metric(ex, evolved_pred))

        # Use median (sorted middle) for robustness
        ex_baseline_scores.sort()
        ex_evolved_scores.sort()
        baseline_scores.append(ex_baseline_scores[len(ex_baseline_scores) // 2])
        evolved_scores.append(ex_evolved_scores[len(ex_evolved_scores) // 2])
    return baseline_scores, evolved_scores


def write_text_guarded(path, text: str, label: str) -> None:
    """Write text, converting FD exhaustion into an explicit, classified exit.

    ``path`` is any object with ``.write_text`` (Path or a test fake).

    The 'error 1' escalations were bare ``OSError: [Errno 24] Too many open
    files`` crashes on artifact writes (and the holdout loop) that surfaced as
    exit 1 and got mislabeled "LLM provider issue" by cron-evolve.sh. EMFILE
    now exits 2 with a hint; other OS errors warn and continue.
    """
    try:
        path.write_text(text)
    except OSError as e:
        if is_emfile(e):
            console.print(f"[red]✗ Could not write {label} ({path}): {EMFILE_HINT}[/red]")
            sys.exit(EXIT_EMFILE)
        console.print(f"[yellow]⚠ Could not write {label} ({path}): {e}[/yellow]")


def estimate_improvement(
    baseline_module,
    optimized_module,
    valset_examples,
    metric,
    lm=None,
    samples: int = 3,
    max_examples: Optional[int] = None,
) -> float:
    """Estimate (evolved − baseline) score delta on the valset.

    Used only when the growth gate trips, to decide whether the extra size
    buys material quality (see config.growth_waiver_min_improvement). Runs
    with the same deterministic setup as the holdout eval.

    ``max_examples`` is None by default → the FULL valset is measured. It
    used to default to the first 12 of 23 examples, but the valset is
    ordered by category, so the first-N prefix systematically under-measured
    candidates that add coverage for later categories — the Aug 4 web-
    research candidate added sections for exactly the categories in the last
    11 examples, so GEPA's full-23 measurement (+0.007) and the harness's
    first-12 measurement (-0.017) disagreed in sign (t_58d11de6). The full
    valset is cheap here: calls are usually dspy-cache hits from the GEPA
    run in the recurring deterministic case. Pass an explicit int to cap
    the example count (kept for callers with tight wall-clock budgets).
    """
    selected = valset_examples if max_examples is None else valset_examples[:max_examples]
    baseline_scores, evolved_scores = run_holdout_evaluation(
        baseline_module,
        optimized_module,
        selected,
        metric,
        lm=lm,
        samples=samples,
    )
    avg_baseline = sum(baseline_scores) / max(1, len(baseline_scores))
    avg_evolved = sum(evolved_scores) / max(1, len(evolved_scores))
    return avg_evolved - avg_baseline


def compactness_penalty(
    candidate_len: int,
    baseline_len: int,
    max_growth: float,
    weight: float,
    ramp: float = 0.0,
) -> float:
    """Growth-based penalty for the GEPA objective (esc-20260803-041142-7c0d).

    GEPA maximizes the metric; without compactness pressure it happily
    proposes bloated skill bodies (+259% in gmail-monitor) that the
    growth_limit constraint gate then rejects after the whole run. This
    penalty subtracts ``weight * growth`` from the metric score when the
    candidate body grows past the soft cap, so the optimizer is steered
    toward compact variants that actually pass the gate.

    Penalty basis (t_58d11de6, web-research 2026-08-04 root cause): the
    original formula penalized only the EXCESS above the soft cap
    (``weight * (growth - max_growth)``), which was structurally too weak in
    the +50-100% band where web-research lands — a +56.5% candidate lost
    only 0.0039 at weight 0.06 (and 0.0097 even at the original 0.15), less
    than the +0.011 raw score GEPA gained from the added content, so the
    optimizer still selected the bloated candidate and the gate rejected it
    after the run. Penalizing TOTAL growth once the soft cap is crossed made
    +56.5% cost ``0.15 * 0.565 = 0.085``, while sub-cap growth stays free.

    Recurrence (t_25acb352, web-research 2026-08-06): the 0.085 total was
    STILL ~6.5x below GEPA's internal raw gain. GEPA never compares
    per-candidate totals — it SUMS the metric over 3-example acceptance
    minibatches and AVERAGES it over the valset for the Pareto front, so the
    penalty's per-example impact (0.085/23 = 0.0037) competed against a
    measured +0.024/example raw gain (summed +0.54 over the 23-example
    valset) and lost. Two changes close the gap:
      * weight raised 0.15 -> 0.6, and
      * a superlinear ramp past the soft cap: the total-growth term is
        multiplied by ``(1 + ramp * excess)`` (excess = growth - max_growth),
        so the marginal cost of bloat rises with the overshoot instead of
        staying flat. +55.9% now costs ``0.6 * 0.559 * (1 + 20*0.059) =
        0.731`` (0.032/example — above the +0.024 observed gain), and the
        whole +50-60% failure band is rejected internally; +60%+ hits the
        1.0 cap (0.043/example at n_val=23), the strongest possible signal.
        Sub-cap growth stays free, and the gmail-monitor +259% bloat is
        capped at 1.0 (the hard growth_limit gate remains the final arbiter).

    ``ramp`` is the superlinear steepening factor (0 = plain total-growth
    basis). Returns 0 when the candidate is at or under the soft cap (or
    inputs are degenerate) — i.e. the pre-fix score is unchanged.
    """
    if weight <= 0 or candidate_len <= baseline_len or baseline_len <= 0:
        return 0.0
    growth = (candidate_len - baseline_len) / baseline_len
    if growth <= max_growth:
        return 0.0
    excess = growth - max_growth
    return min(1.0, weight * growth * (1.0 + ramp * excess))


# Hard absolute size-cap steering (t_0106aca8 / esc-20260807-001948-42fa).
# The growth-based compactness penalty is BODY-relative and only engages past
# the +50% soft cap — it says nothing about the absolute max_skill_size gate,
# which measures the FULL artifact (frontmatter + body). For any baseline
# above ~67% of the cap the two gates disagree: task-orchestrator run
# 20260807_001947 (baseline 18,656/20,000 full = 93%) selected a +11.9% body
# candidate that passed the growth gate unpenalized yet reassembled to
# 20,501 chars — 501 over the hard cap — and was rejected AFTER the whole
# run. An over-cap candidate can never deploy, so it must never win the
# Pareto front: deduct the maximum (cliff, not a ramp — the gate is a hard
# reject, so an over-cap candidate has zero deployable value regardless of
# raw quality). The reflection feedback below tells the optimizer the exact
# overage so the next proposal tightens.
SIZE_CAP_PENALTY = 1.0


def size_cap_penalty(candidate_full_len: int, max_skill_size: int) -> float:
    """Hard-veto deduction for candidates over the absolute size cap.

    Returns 0 at/under the cap, SIZE_CAP_PENALTY when over.
    ``candidate_full_len`` is the FULL reassembled artifact length
    (frontmatter + body) — the same quantity ``_check_size`` measures.
    """
    if max_skill_size <= 0 or candidate_full_len <= max_skill_size:
        return 0.0
    return SIZE_CAP_PENALTY


def format_failed_constraints(results) -> str:
    """One-line actionable summary of failed constraints for logs + metrics.

    Replaces the generic "constraints FAILED" reason that left the failure
    tracker and escalation tickets with no actionable detail (t_0106aca8):
    each failure is named with its message, e.g.
    ``size_limit: Size exceeded: 20501/20000 chars (501 over)``.
    Returns "" when everything passed.
    """
    failed = [c for c in results if not c.passed]
    return "; ".join(f"{c.constraint_name}: {c.message}" for c in failed)


def _section_content_markers(body: str) -> set:
    """Distinctive content markers of a section body.

    These are the tokens whose presence in a candidate proves the section's
    capability survives: backtick identifiers, script filenames, and home
    paths (e.g. ``gmail-send.py``, ``~/.hermes/scripts``). Header text alone
    is NOT a marker — GEPA legitimately rewords headers, and exact header
    matching vetoed every candidate (all scored the max 0.25 penalty), even
    ones whose raw embedding score beat baseline (t_ad534cdc run 3: 6/17
    candidates beat baseline raw but ALL were rejected).
    """
    markers = set()
    markers.update(re.findall(r"`([^`]+)`", body))       # `gmail-send.py`
    markers.update(re.findall(r"[\w-]+\.py\b", body))    # gmail-send.py
    markers.update(re.findall(r"~[\w./-]+", body))       # ~/.hermes/scripts
    return {m for m in markers if len(m) >= 4}


def _extract_sections(markdown_text: str) -> list:
    """Split markdown into (header, body) section pairs."""
    matches = list(re.finditer(r"^(#{1,4})\s+(.+?)\s*$", markdown_text, flags=re.MULTILINE))
    if not matches:
        return []
    sections = []
    for i, m in enumerate(matches):
        header = m.group(0).strip()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown_text)
        body = markdown_text[m.end():end].strip()
        sections.append((header, body))
    return sections


def section_anchor_penalty(
    baseline_text: str,
    candidate_text: str,
    weight: float = 0.05,
    max_penalty: float = 0.25,
) -> float:
    """Section-coverage anchor penalty for the GEPA objective (design C2).

    The semantic metric (skill_fitness_metric) only scores OUTPUT similarity,
    so a candidate that silently drops a whole skill section — e.g. gmail-
    monitor's \"Send an email\" (gmail-send.py) section — can still score well
    whenever the valset has no examples exercising that section. That is the
    exact failure mode behind the zero-diff baseline replay (t_d4123480):
    GEPA's best candidate was a monitor-focused rewrite that dropped the
    send-email section and scored below baseline only on the (send-email-less)
    valset aggregate.

    This anchor pins the candidate to the baseline's sections by CONTENT:
    a section is "covered" when the candidate retains any of the section's
    distinctive content markers (script names, paths, backtick identifiers).
    A candidate that rewords/restructures headers but keeps the capability
    is NOT penalized (verified t_ad534cdc run 3: iter1 had HIGHER raw
    embedding score than baseline but exact-header matching vetoed it); a
    candidate that drops the capability entirely (e.g. no gmail-send.py
    anywhere) loses ``weight`` per missing section, capped at
    ``max_penalty``. FALLBACK-ONLY by design — modest weight, so outright
    deletion is costly without vetoing legitimate restructures.

    Sections with NO extractable content markers (pure container headers
    like ``## Usage``, or prose-only sections) are treated as covered by
    definition: a rename is indistinguishable from deletion at the text
    level, and penalizing renames is exactly the false positive C2 exists to
    avoid (t_58d11de6 reconciled the impl with the design intent: a
    marker-less header rename was being penalized 0.05, contradicting
    "reworded headers are free"). Capability is proven by content markers,
    so a section without any carries nothing to anchor.

    The caller applies this per example; to keep the cost per-CANDIDATE
    (``weight`` per missing section total, not per example) divide by the
    number of examples the metric is summed over.

    Returns 0 when every baseline section is still covered by the candidate
    (or inputs are degenerate) — i.e. the pre-C2 score is unchanged.
    """
    if weight <= 0 or not baseline_text or not candidate_text:
        return 0.0
    sections = _extract_sections(baseline_text)
    if not sections:
        return 0.0
    missing = 0
    for header, body in sections:
        markers = _section_content_markers(body)
        if markers:
            # Capability is proven by content: ANY surviving marker covers
            # the section. If ALL distinctive markers are gone the
            # capability is deleted even when a similar header remains —
            # do not fall back to header matching here.
            if any(m in candidate_text for m in markers):
                continue
            missing += 1
            continue
        # Marker-less section — nothing distinctive to anchor; renames and
        # restructures are free (see docstring).
        continue
    if missing == 0:
        return 0.0
    return min(max_penalty, weight * missing)


def gepa_penalty_deduction(
    candidate_text: str,
    baseline_body: str,
    config: EvolutionConfig,
    n_val: int,
    frontmatter: Optional[str] = None,
) -> float:
    """Per-example GEPA metric deduction (compactness + section anchor + size cap), /n_val.

    GEPA SUMS the metric over its valset/subsample (2-3 examples on
    subsamples, the full valset on full evals), so a per-CANDIDATE cost must
    be divided by the number of examples the sum runs over — applying it raw
    per example multiplied it by n_val and vetoed every over-cap candidate
    regardless of raw quality (gmail-monitor no-op runs 20260805_*: GEPA
    proposed 17 candidates and rejected all 16 over-cap ones on the
    compactness term alone; t_a9db0342). This is the same normalization the
    section-anchor penalty got in t_ad534cdc; both penalties share one
    divisor here so the summed cost over n_val examples equals the
    per-candidate cost exactly once:

        sum_i (compact + anchor) / n_val == compact + anchor

    e.g. gmail-monitor cand 1 (+95.8% growth, run 20260805_120220):
    compact = 0.15 * 0.958 = 0.1437 total on any subsample — the pre-fix
    code subtracted 0.1437 PER example, i.e. 0.287-0.431 on 2-3-example
    subsample sums, which is most/all of the observed rejection gaps
    (0.39-0.72). Sub-cap candidates (growth <= max_prompt_growth) still pay
    0 — the pre-fix score is unchanged for them.

    Returns the deduction for ONE example (0 when the candidate is at or
    under the soft cap and keeps every baseline section).

    When ``frontmatter`` is provided, a third term joins the sum: the hard
    absolute size-cap veto (t_0106aca8). The size_limit gate measures the
    FULL reassembled artifact (frontmatter + body), while the compactness
    term is body-relative — so a near-cap baseline can produce a candidate
    that passes the growth gate yet exceeds max_skill_size (task-orchestrator
    run 20260807_001947: +11.9% body growth, 20,501/20,000 full). The veto
    makes such candidates unselectable. With ``frontmatter=None`` (legacy
    callers/tests) the term is skipped and the deduction is unchanged.
    """
    n = max(1, n_val)
    compact = compactness_penalty(
        len(candidate_text),
        len(baseline_body),
        config.max_prompt_growth,
        config.compactness_weight,
        config.compactness_ramp,
    )
    anchor = section_anchor_penalty(
        baseline_body,
        candidate_text,
        config.section_anchor_weight,
        config.section_anchor_max_penalty,
    )
    sizecap = 0.0
    if frontmatter is not None:
        sizecap = size_cap_penalty(
            len(reassemble_skill(frontmatter, candidate_text)),
            config.max_skill_size,
        )
    return (compact + anchor + sizecap) / n


# Length-budget guidance for GEPA's reflection prompt (t_25acb352).
# The soft cap is +50%; the optimizer target is +45% so candidates stop
# overshooting by ~5-6% and getting rejected by the gate. GEPA renders the
# metric's feedback verbatim into every reflection minibatch, so this
# message is the "explicit length budget instruction in the optimizer
# prompt" — it makes the reflection LLM tighten over-budget instructions.
GEPA_LENGTH_BUDGET_TARGET = 0.45  # net growth must stay under +45%


def _gepa_length_budget_feedback(
    candidate_text: str,
    baseline_body: str,
    config: EvolutionConfig,
    frontmatter: Optional[str] = None,
) -> str:
    """Reflection-prompt feedback steering the optimizer toward compact bodies.

    Returns a short, directive message stating the candidate's current size
    relative to the baseline and the length budget. When the candidate is
    under the target it confirms the budget is met (cheap reinforcement);
    when it is over, it states the violation in numbers and tells the
    optimizer to tighten. Always ends with the hard rule so the reflection
    LLM cannot miss it: "Net growth must stay under +45% (soft cap +50%)."

    When ``frontmatter`` is provided, an absolute-cap sentence is added
    (t_0106aca8): the size_limit gate measures the FULL artifact
    (frontmatter + body), and the growth budget alone let a +11.9% candidate
    sail past the hard 20K cap on a 93%-of-cap baseline (task-orchestrator
    run 20260807_001947). The optimizer must see the absolute headroom — it
    is the binding constraint on near-cap baselines. With
    ``frontmatter=None`` (legacy callers/tests) the message is unchanged.
    """
    baseline_len = len(baseline_body or "")
    candidate_len = len(candidate_text or "")
    abs_line = ""
    if frontmatter is not None:
        full_len = len(reassemble_skill(frontmatter, candidate_text or ""))
        cap = config.max_skill_size
        if full_len > cap:
            over = full_len - cap
            abs_line = (
                f" CRITICAL: the full skill file (frontmatter + instruction) "
                f"is {full_len:,} chars — {over:,} OVER the hard {cap:,}-char "
                f"size cap. An over-cap candidate is ALWAYS rejected by the "
                f"size gate regardless of quality. Shorten the instruction by "
                f"at least {over:,} chars."
            )
        else:
            abs_line = (
                f" The full skill file is {full_len:,}/{cap:,} chars "
                f"({cap - full_len:,} chars of headroom) — never cross the "
                f"hard size cap."
            )
    if baseline_len <= 0:
        return (
            f"Keep the instruction concise.{abs_line} "
            "Net growth must stay under +45% (soft cap +50%)."
        )
    growth = (candidate_len - baseline_len) / baseline_len
    growth_pct = f"{growth:+.1%}"
    size_line = (
        f"The current skill instruction is {candidate_len:,} chars "
        f"({growth_pct} vs the {baseline_len:,}-char baseline)."
    )
    if growth <= GEPA_LENGTH_BUDGET_TARGET:
        verdict = (
            f"This is within the +{GEPA_LENGTH_BUDGET_TARGET:.0%} length budget."
        )
    else:
        verdict = (
            f"This EXCEEDS the +{GEPA_LENGTH_BUDGET_TARGET:.0%} length budget — "
            f"the extra size will be penalized and likely rejected by the "
            f"growth gate. Tighten the instruction: merge redundant sections, "
            f"remove duplicated guidance, and keep only high-signal wording "
            f"while preserving every capability."
        )
    return (
        f"{size_line} {verdict}{abs_line} "
        f"Net growth must stay under +{GEPA_LENGTH_BUDGET_TARGET:.0%} "
        f"(soft cap +{config.max_prompt_growth:.0%})."
    )

# ── Timeout budget (t_316c92c4) ──────────────────────────────────────────
# The cron harness wraps evolution in `gtimeout 480` (cron-evolve.sh) and
# SIGKILLs the process on expiry — any progress is lost. To fit inside that
# budget we (a) bound every LLM call with a per-call timeout + retry cap,
# (b) guard the holdout phase with an in-process wall-clock budget so it
# degrades to a PARTIAL result instead of a kill, and (c) cache holdout
# scores across runs so warm runs skip the 144-call holdout phase entirely.
DEFAULT_MAX_BUDGET_SECONDS = 600  # must match cron-evolve.sh `gtimeout 600`
DEFAULT_LLM_TIMEOUT_SECONDS = 60  # per-attempt; litellm default is 600s
DEFAULT_LLM_RETRIES = 2           # per-call; dspy default is 8
DEFAULT_LLM_MAX_ATTEMPTS = 3      # total attempts (1 initial + 2 retries)
DEFAULT_RETRY_BASE_SECONDS = 1.0  # jittered backoff: base * 2**attempt
DEFAULT_RETRY_MAX_SECONDS = 20.0  # backoff cap — a retry wait must never eat the budget
DEFAULT_GEPA_NUM_THREADS = 4      # parallel rollout evaluation (t_e94c1411)
GEPA_TIME_BUDGET_RESERVE_SECONDS = 150  # kept for validate + holdout + report after GEPA
# t_efc5a4be (change 3): default CAP on the GEPA phase, raised 180 -> 300.
# Root cause (t_c6854d26): at 180s the cap was the binding constraint — the
# stopper fired before GEPA could evaluate candidates on the valset, and
# pipeline-verification produced its 4th consecutive zero-diff. Wall-time
# bound: 300s budget + ~44s stopper overshoot (fires only BETWEEN
# iterations; an in-flight iteration overshoots) + ~35s parallel cold
# holdout (4 threads) + ~10s validate/report ~= 400s — safely under the
# 590s in-process watchdog (max_budget 600 - WATCHDOG_LEAD 10), so the
# t_e94c1411 timeout guarantee is preserved. Regression-tested in
# tests/skills/test_gepa_acceptance_config.py. Deeper optimization is still
# available via --gepa-time-budget for manual runs.
DEFAULT_GEPA_TIME_BUDGET_SECONDS = 300
GEPA_STOPPER_OVERSHOOT_SECONDS = 44   # observed in-flight-iteration overshoot bound
GEPA_HOLDOUT_PHASE_SECONDS = 35       # parallel cold holdout at 4 threads
GEPA_REPORT_PHASE_SECONDS = 10        # validate + report + metrics write

# ── GEPA acceptance/eval configuration (t_efc5a4be; root cause t_c6854d26) ──
# pipeline-verification run 20260807_120902: GEPA proposed 6 real rewrites
# and rejected all 6 — the zero-diff was structurally guaranteed by config,
# not skill quality (candidates beat baseline on 6/9 train examples, mean
# embedding 0.513 vs 0.488):
#   * acceptance minibatches came from the TRAINSET while selection/deploy
#     target the valset/holdout (misaligned — the gmail-monitor lesson);
#   * 3-example minibatch sums had a noise floor of ~0.108, at/above 3 of
#     the 6 raw rejection margins (0.012/0.10/0.12);
#   * 4/6 candidates were 52-83% over the +50% growth cap and paid
#     0.088-0.2/example compactness deductions — undeployable by design;
#   * the verbosity penalty was a constant -0.300 on every output.
DEFAULT_GEPA_MINIBATCH_SIZE = 12       # t_25833986: full valset (25/12/13 dataset) — a 5-example minibatch accepted candidates that regressed on the n=13 deploy gate (run 20260816_001107: accepted +0.04 minibatch, mean_delta -0.061 at gate)
GEPA_ACCEPTANCE_MINIBATCH_SOURCE = "valset"  # sample acceptance minibatches from valset, not trainset
METRIC_NOISE_SIGMA = 0.063             # per-example metric noise, mean of measured 0.043-0.078 (t_c6854d26)
# t_d39a8101: RESTORED 2.0 (was relaxed 2.0->1.0 in t_20b37b5c). The web-research
# run 20260817_040746 passed the relaxed 1-sigma gate (margin 0.0129) with mean
# delta +0.0153 that FAILS the original 2-sigma rule (margin 0.0257) and is 100%
# driven by one holdout outlier — the relaxation made the gate accept noise.
# Sub-noise genuine gains must be demonstrated on a larger/lower-variance
# valset, not by lowering the noise floor.
ACCEPTANCE_SIGMA_MULTIPLE = 2.0
# t_d39a8101: reject candidates whose mean delta is carried by a SINGLE example
# (outlier concentration). t_fb14c281: 100% of web-research's +0.0153 mean came
# from one +0.3669 holdout example; removing it left ~0.0000. A mean delta that
# is ~all one example is not evidence of a skill-wide improvement even when the
# median guard passes (median can be positive while the gain is illusory).
OUTLIER_CONCENTRATION_THRESHOLD = 0.99  # reject when max|delta| >= 99% of sum|deltas|


def noise_aware_acceptance(
    baseline_scores: list,
    candidate_scores: list,
    sigma: float = METRIC_NOISE_SIGMA,
    sigma_multiple: float = ACCEPTANCE_SIGMA_MULTIPLE,
) -> dict:
    """Paired noise-aware acceptance gate (t_efc5a4be, changes 2+6).

    Compares baseline vs candidate on the SAME examples (paired per-example
    deltas; each score is already median-of-3 aggregated over samples — the
    holdout path's ``--holdout-samples 3``). A candidate is accepted only
    when the mean delta exceeds ``sigma_multiple * sigma / sqrt(n)`` — the
    2-sigma noise floor of the mean estimator — AND the median delta is
    positive (a single outlier example cannot carry the decision).

    t_d39a8101: additionally rejects when the mean delta is concentrated in
    a SINGLE example (outlier concentration >= OUTLIER_CONCENTRATION_THRESHOLD
    of the summed |deltas|). The median guard alone is insufficient: web-
    research 20260817_040746 had a positive median while 100% of the mean
    delta came from one +0.3669 holdout example (t_fb14c281).
    """
    n = min(len(baseline_scores), len(candidate_scores))
    if n == 0:
        return {
            "accepted": False, "reason": "no_scores", "n": 0,
            "mean_delta": None, "median_delta": None, "margin": None,
            "sigma": sigma, "sigma_multiple": sigma_multiple,
        }
    margin = sigma_multiple * sigma / math.sqrt(n)
    deltas = [c - b for b, c in zip(baseline_scores[:n], candidate_scores[:n])]
    mean_delta = sum(deltas) / n
    median_delta = statistics.median(deltas)
    # Outlier-concentration check (t_d39a8101): one example carrying ~all of
    # the summed |deltas| means the mean is not a skill-wide signal.
    sum_abs = sum(abs(d) for d in deltas)
    max_abs = max((abs(d) for d in deltas), default=0.0)
    outlier_concentration = (max_abs / sum_abs) if sum_abs > 0 else 0.0
    outlier_rejected = outlier_concentration >= OUTLIER_CONCENTRATION_THRESHOLD
    accepted = (mean_delta > margin and median_delta > 0 and not outlier_rejected)
    return {
        "accepted": accepted,
        "reason": ("outlier_concentration" if outlier_rejected else
                   "margin_above_noise_floor" if accepted else
                   "below_noise_floor" if mean_delta <= margin else
                   "median_not_positive"),
        "n": n,
        "mean_delta": mean_delta,
        "median_delta": median_delta,
        "margin": margin,
        "sigma": sigma,
        "sigma_multiple": sigma_multiple,
        "sample_aggregation": "median-of-3",
        "outlier_concentration": outlier_concentration,
        "outlier_rejected": outlier_rejected,
    }


def acceptance_config_dict() -> dict:
    """The GEPA acceptance/eval config values recorded in metrics.json (t_efc5a4be)."""
    return {
        "gepa_time_budget_seconds": DEFAULT_GEPA_TIME_BUDGET_SECONDS,
        "gepa_minibatch_size": DEFAULT_GEPA_MINIBATCH_SIZE,
        "gepa_acceptance_minibatch_source": GEPA_ACCEPTANCE_MINIBATCH_SOURCE,
        "acceptance_noise_sigma": METRIC_NOISE_SIGMA,
        "acceptance_sigma_multiple": ACCEPTANCE_SIGMA_MULTIPLE,
        "verbosity_penalty_mode": "relative_smooth",
    }


class OverCapProposalRejected(Exception):
    """Raised inside the instruction proposer to abort an over-cap proposal.

    GEPA's reflective proposer catches proposer exceptions, logs them, and
    returns None — the iteration ends with NO candidate evaluation, so a
    rejected over-cap proposal costs zero rollout calls (t_efc5a4be, change 4).
    """


class SizeCappedInstructionProposer:
    """GEPA ProposalFn that hard-prevents over-cap candidates BEFORE evaluation
    (t_efc5a4be, change 4).

    Root cause (t_c6854d26, pipeline-verification 20260807_120902): 4 of 6
    GEPA proposals were 55.0/56.4/83.4/52.1% over the +50% growth soft cap.
    Each paid 0.088-0.2/example in compactness deductions and was
    undeployable regardless of raw quality — the metric's length-budget
    feedback only steered the NEXT proposal, so over-cap candidates kept
    burning reflection + evaluation budget.

    This proposer wraps GEPA's default reflection proposal:
      1. propose via the default InstructionProposalSignature;
      2. if the proposal exceeds the +50% growth cap (or the hard absolute
         size cap), REPAIR once: re-run reflection with an explicit
         size-violation record appended to the reflective dataset;
      3. if still over cap, REJECT by raising OverCapProposalRejected —
         GEPA catches it and skips the iteration before any rollout eval.

    ``propose_fn`` is injectable for tests (no LM needed); None uses the
    live reflection LM from dspy.settings (dspy's GEPA adapter invokes the
    proposer inside ``dspy.context(lm=reflection_lm)``).
    """

    def __init__(self, baseline_body: str, config, frontmatter: Optional[str] = None,
                 max_repairs: int = 1, propose_fn=None):
        self.baseline_body = baseline_body or ""
        self.config = config
        self.frontmatter = frontmatter
        self.max_repairs = max_repairs
        self._propose_fn = propose_fn
        self.stats = {"proposals": 0, "under_cap": 0, "over_cap": 0,
                      "repaired": 0, "rejected": 0}

    def _over_cap(self, text: str) -> bool:
        base_len = max(1, len(self.baseline_body))
        growth = len(text) / base_len - 1.0
        if growth > self.config.max_prompt_growth:
            return True
        if self.frontmatter is not None:
            full_len = len(reassemble_skill(self.frontmatter, text))
            if full_len > self.config.max_skill_size:
                return True
        return False

    def _default_propose(self, candidate, reflective_dataset, components_to_update):
        from gepa.strategies.instruction_proposal import InstructionProposalSignature

        lm = dspy.settings.lm
        if lm is None:
            raise RuntimeError("SizeCappedInstructionProposer needs a reflection LM in dspy.settings")

        def lm_call(prompt: str) -> str:
            outputs = [o if isinstance(o, str) else o["text"] for o in lm(prompt)]
            return outputs[0]

        out = {}
        for name in components_to_update:
            if name not in reflective_dataset or not reflective_dataset.get(name):
                continue
            out[name] = InstructionProposalSignature.run(
                lm=lm_call,
                input_dict={
                    "current_instruction_doc": candidate[name],
                    "dataset_with_feedback": reflective_dataset[name],
                    "prompt_template": None,
                },
            )["new_instruction"]
        return out

    def _repair_dataset(self, name, reflective_dataset, over_text):
        base_len = max(1, len(self.baseline_body))
        growth = len(over_text) / base_len - 1.0
        cap = self.config.max_prompt_growth
        max_len = int(base_len * (1 + GEPA_LENGTH_BUDGET_TARGET))
        record = {
            "Inputs": {"note": "size-cap violation on the previous rewrite attempt"},
            "Generated Outputs": (
                f"The previous rewrite was {len(over_text)} chars "
                f"({growth:+.1%} over the {base_len}-char baseline)."
            ),
            "Feedback": (
                f"REJECTED — the rewrite grew the instruction by {growth:+.1%}, "
                f"over the hard +{cap:.0%} growth cap; such a candidate can "
                f"never be deployed regardless of quality. Rewrite the "
                f"instruction in <= {max_len} chars: preserve every capability "
                f"and section, merge redundant guidance, drop duplicated or "
                f"low-signal wording, keep the wording dense."
            ),
        }
        return list(reflective_dataset.get(name) or []) + [record]

    def __call__(self, candidate, reflective_dataset, components_to_update):
        propose = self._propose_fn or self._default_propose
        new_texts = propose(candidate, reflective_dataset, components_to_update)
        self.stats["proposals"] += 1
        result = {}
        for name, text in new_texts.items():
            if not self._over_cap(text):
                self.stats["under_cap"] += 1
                result[name] = text
                continue
            self.stats["over_cap"] += 1
            repaired = text
            for _ in range(self.max_repairs):
                repair_dataset = dict(reflective_dataset)
                repair_dataset[name] = self._repair_dataset(name, reflective_dataset, repaired)
                repaired_map = propose(candidate, repair_dataset, [name])
                repaired = repaired_map.get(name, repaired)
                if not self._over_cap(repaired):
                    self.stats["repaired"] += 1
                    break
            if self._over_cap(repaired):
                self.stats["rejected"] += 1
                raise OverCapProposalRejected(
                    f"proposal for '{name}' stayed over the +{self.config.max_prompt_growth:.0%} "
                    f"growth cap after {self.max_repairs} repair(s) "
                    f"({len(repaired)} chars vs baseline {len(self.baseline_body)})"
                )
            result[name] = repaired
        return result


class AcceptanceMarginRecorder:
    """GEPA callback recording per-candidate acceptance margins (t_efc5a4be).

    The live-verification evidence for the noise-aware acceptance rule:
    every rejected candidate's (old_sum, new_sum, margin) lands in
    metrics.json under ``candidate_margins`` so margins can be compared
    against the noise floor instead of re-derived from logs.
    """

    def __init__(self):
        self.candidates = []

    @staticmethod
    def _get(event, key, default=None):
        return event.get(key, default) if hasattr(event, "get") else getattr(event, key, default)

    def on_candidate_accepted(self, event):
        self.candidates.append({
            "iteration": self._get(event, "iteration"),
            "accepted": True,
            "new_score": self._get(event, "new_score"),
        })

    def on_candidate_rejected(self, event):
        old = self._get(event, "old_score")
        new = self._get(event, "new_score")
        self.candidates.append({
            "iteration": self._get(event, "iteration"),
            "accepted": False,
            "old_score": old,
            "new_score": new,
            "margin": (new - old) if (old is not None and new is not None) else None,
            "reason": self._get(event, "reason"),
        })

# ── LLM cost accounting (t_686b72e6) ─────────────────────────────────────
# Reported evolution cost used to be a duration formula (cron: $0.005/s),
# which is not auditable: a cache-replay run (0 live LLM calls) "cost" the
# same as a full live run. From here metrics.json carries REAL usage
# captured via a litellm success callback — live calls + prompt/completion
# tokens (including deepseek prompt-cache hits) and a measured USD cost
# computed from the single PRICE table below. The duration formula stays,
# labeled cost_usd_duration_approx, as the fallback; a documented estimate
# (live calls x avg tokens x price) is labeled cost_usd_estimated.
#
# Single source of truth for provider pricing — USD per 1M tokens.
# deepseek-chat (V3.x): https://api-docs.deepseek.com/quick_start/pricing
# Input splits cache hits from misses; deepseek reports cached input tokens
# via usage.prompt_tokens_details.cached_tokens.
_DEEPSEEK_CHAT_PRICES = {
    "input_per_1m": 0.27,             # cache miss
    "input_cache_hit_per_1m": 0.07,   # server-side prompt cache hit
    "output_per_1m": 1.10,
}
LLM_PRICES = {
    "deepseek/deepseek-chat": _DEEPSEEK_CHAT_PRICES,
    # litellm normalizes the model name in the success-callback kwargs
    # (drops the provider prefix: "deepseek/deepseek-chat" -> "deepseek-chat"),
    # so both spellings must resolve to the same rates.
    "deepseek-chat": _DEEPSEEK_CHAT_PRICES,
}
# Unknown models fall back to deepseek-chat's rates so a price-table miss
# degrades to a documented estimate, never a crash.
DEFAULT_LLM_PRICE = _DEEPSEEK_CHAT_PRICES
# Estimate fallback (only when usage capture is unavailable): average tokens
# per live call, ~60/40 prompt/completion split on deepseek-chat eval calls.
AVG_TOKENS_PER_CALL_ESTIMATE = 1500
ESTIMATED_PROMPT_SPLIT = 0.6


class UsageTracker:
    """Accumulate live LLM usage via a litellm success callback (t_686b72e6).

    litellm invokes plain callables as ``callback(kwargs, response,
    start_time, end_time)`` after every live completion. dspy's own
    request cache serves hits WITHOUT reaching litellm, so only real API
    calls are counted — a full cache-replay run reports 0 calls / $0.00,
    which is the auditable truth this ticket exists to surface.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.live_calls = 0
        self.prompt_tokens = 0
        self.prompt_tokens_cached = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.by_model = {}

    def on_success(self, kwargs, completion_response, start_time, end_time):
        """litellm success-callback entry point. Never raises."""
        try:
            usage = getattr(completion_response, "usage", None)
            if usage is None:
                return
            model = (kwargs or {}).get("model") or "unknown"
            prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion = int(getattr(usage, "completion_tokens", 0) or 0)
            cached = 0
            details = getattr(usage, "prompt_tokens_details", None)
            if details is not None:
                cached = int(getattr(details, "cached_tokens", 0) or 0)
            with self._lock:
                self.live_calls += 1
                self.prompt_tokens += prompt
                self.prompt_tokens_cached += cached
                self.completion_tokens += completion
                self.total_tokens += prompt + completion
                m = self.by_model.setdefault(model, {
                    "live_calls": 0, "prompt_tokens": 0,
                    "prompt_tokens_cached": 0, "completion_tokens": 0,
                })
                m["live_calls"] += 1
                m["prompt_tokens"] += prompt
                m["prompt_tokens_cached"] += cached
                m["completion_tokens"] += completion
        except Exception:
            # Accounting must never break an evolution run.
            pass

    def snapshot(self) -> dict:
        """Thread-safe copy of the accumulated usage."""
        with self._lock:
            return {
                "live_calls": self.live_calls,
                "prompt_tokens": self.prompt_tokens,
                "prompt_tokens_cached": self.prompt_tokens_cached,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "by_model": {k: dict(v) for k, v in self.by_model.items()},
            }

    def cost_usd(self, prices: Optional[dict] = None) -> float:
        """Measured USD cost from accumulated usage + the PRICE table."""
        prices = prices if prices is not None else LLM_PRICES
        total = 0.0
        for model, stat in self.by_model.items():
            p = prices.get(model) or DEFAULT_LLM_PRICE
            cached = stat["prompt_tokens_cached"]
            uncached = max(0, stat["prompt_tokens"] - cached)
            total += uncached * p["input_per_1m"] / 1_000_000
            total += cached * p.get("input_cache_hit_per_1m", p["input_per_1m"]) / 1_000_000
            total += stat["completion_tokens"] * p["output_per_1m"] / 1_000_000
        return round(total, 6)


def register_usage_tracker(tracker: UsageTracker) -> bool:
    """Attach *tracker* to litellm's global success callbacks.

    Returns True when litellm is available and the callback registered;
    False when it isn't (the caller then falls back to a documented
    estimate).
    """
    try:
        import litellm
    except Exception:
        return False
    try:
        manager = getattr(litellm, "logging_callback_manager", None)
        if manager is not None and hasattr(manager, "add_litellm_success_callback"):
            manager.add_litellm_success_callback(tracker.on_success)
        elif tracker.on_success not in litellm.success_callback:
            litellm.success_callback.append(tracker.on_success)
        return True
    except Exception:
        return False


def build_cost_accounting_metrics(
    tracker: UsageTracker,
    usage_captured: bool,
    elapsed_seconds: float,
    holdout_calls_made: int = 0,
) -> dict:
    """Assemble the cost/usage block for metrics.json (t_686b72e6).

    Three distinguishable cost fields:
      cost_usd_measured         — real tokens x PRICE table (0.0 for a
                                  cache-replay run with 0 live calls)
      cost_usd_estimated        — documented estimate, only when usage
                                  capture was unavailable: live_calls x
                                  AVG_TOKENS_PER_CALL_ESTIMATE x price
                                  (60/40 prompt/completion split)
      cost_usd_duration_approx  — legacy duration formula (fallback only)
    plus the raw token counts and the price table the measured value uses.
    """
    usage = tracker.snapshot()
    duration_approx = round(max(elapsed_seconds * 0.005, 0.3), 2)
    if usage_captured:
        measured = tracker.cost_usd()
        estimated = None
        cost_source = "measured"
        formula = "sum(prompt/completion tokens x LLM_PRICES per-1M rates)"
    else:
        measured = None
        live_calls = usage["live_calls"] or holdout_calls_made or 0
        p = DEFAULT_LLM_PRICE
        est_input = live_calls * AVG_TOKENS_PER_CALL_ESTIMATE * ESTIMATED_PROMPT_SPLIT
        est_output = live_calls * AVG_TOKENS_PER_CALL_ESTIMATE * (1 - ESTIMATED_PROMPT_SPLIT)
        estimated = round(
            (est_input * p["input_per_1m"] + est_output * p["output_per_1m"]) / 1_000_000,
            6,
        )
        cost_source = "estimated"
        formula = (
            f"live_calls x {AVG_TOKENS_PER_CALL_ESTIMATE} tokens/call x price "
            f"({ESTIMATED_PROMPT_SPLIT:.0%} prompt / {1 - ESTIMATED_PROMPT_SPLIT:.0%} "
            f"completion split) — usage capture unavailable"
        )
    return {
        "usage": usage,
        "cost_usd_measured": measured,
        "cost_usd_estimated": estimated,
        "cost_usd_duration_approx": duration_approx,
        "cost_source": cost_source,
        "cost_formula": formula,
        "price_table": LLM_PRICES,
    }


# Transient API failures worth a jittered retry. Anything else (auth,
# bad request, context length) re-raises immediately — retrying those
# just burns budget.
TRANSIENT_LLM_ERRORS = (
    RateLimitError,
    APIConnectionError,
    ServiceUnavailableError,
    InternalServerError,
    LiteLLMTimeout,
)


class JitteredRetryLM(dspy.LM):
    """dspy.LM with per-call timeout + jittered exponential backoff (t_e94c1411).

    Root cause: GEPA rollouts are sequential LLM calls with ~3x time-of-day
    latency variance (1.3s-4.2s/call on deepseek-chat). With num_threads > 1
    the calls run concurrently, so transient 429/5xx responses would retry in
    lockstep under litellm's non-jittered ``wait_exponential`` (or worse, the
    default ``constant_retry`` strategy) and collide again — the classic
    thundering-herd pattern. Full jitter (``uniform(0, cap)`` per AWS
    architecture blog) decorrelates the retries.

    ``num_retries`` is forced to 0 on the inner litellm call so ALL retry
    policy lives here: per-attempt timeout stays at ``timeout_s`` and the
    total wait is bounded by
    ``max_attempts * (timeout_s + max_delay)`` — a single stuck call can
    never exceed its slice of the evolution budget.
    """

    def __init__(self, model: str, *, timeout_s: int = DEFAULT_LLM_TIMEOUT_SECONDS,
                 max_attempts: int = DEFAULT_LLM_MAX_ATTEMPTS,
                 base_delay: float = DEFAULT_RETRY_BASE_SECONDS,
                 max_delay: float = DEFAULT_RETRY_MAX_SECONDS, **kwargs):
        kwargs.pop("num_retries", None)
        super().__init__(model, timeout=timeout_s, num_retries=0, **kwargs)
        self._jb_max_attempts = max_attempts
        self._jb_base_delay = base_delay
        self._jb_max_delay = max_delay

    def __call__(self, *args, **kwargs):
        last_exc: Optional[Exception] = None
        for attempt in range(1, self._jb_max_attempts + 1):
            try:
                return super().__call__(*args, **kwargs)
            except TRANSIENT_LLM_ERRORS as e:
                last_exc = e
                if attempt == self._jb_max_attempts:
                    raise
                cap = min(self._jb_max_delay,
                          self._jb_base_delay * (2 ** (attempt - 1)))
                delay = random.uniform(0, cap)
                print(f"  ⚠ transient LLM error ({type(e).__name__}), "
                      f"retry {attempt}/{self._jb_max_attempts - 1} in {delay:.1f}s")
                time.sleep(delay)
        assert last_exc is not None  # unreachable — loop either returns or raises
        raise last_exc


def make_lm(model: str, *, cache: bool = True) -> dspy.LM:
    """Build a dspy.LM with a bounded per-call timeout and retry budget.

    dspy/litellm defaults allow a single stalled call to hang for 600s+ with
    8 retries — longer than the entire 480s evolution budget. A stalled call
    must instead raise quickly so the harness can classify it (API error)
    rather than burn the budget and get SIGKILLed with no output. Retries on
    transient errors use jittered exponential backoff so parallel GEPA
    rollouts don't re-collide on rate limits (t_e94c1411).

    ``cache=False`` (t_e3ae2041, --fresh) disables dspy's request cache
    (memory + disk) for this LM, forcing every call live — verification
    runs must not replay ~/.dspy_cache entries.
    """
    return JitteredRetryLM(model, timeout_s=DEFAULT_LLM_TIMEOUT_SECONDS,
                           cache=cache)


# ── Holdout cache-key versioning (t_e3ae2041) ────────────────────────────
# The Aug 2026 short-form-video run (20260816_160803) replayed 78/78 stale
# cached scores: 0 live holdout calls, headline 0.354 identical to the
# 20260816_002713 run, while two cold live runs measure true baseline ~0.31
# (suspected deepseek-chat model-version drift). Root cause: the key lacked
# the metric and model VERSIONS, so a metric or model change never
# invalidated entries. The key now carries a schema tag, the metric
# implementation+model identity, and a model-version component.
HOLDOUT_CACHE_KEY_SCHEMA = "v3"

# Operator pin for the eval-model VERSION. The model NAME (e.g.
# deepseek/deepseek-chat) is already in the key, but providers like DeepSeek
# silently serve newer weights under the same name. Set this env var when a
# model change is detected (e.g. "deepseek-chat@2026-08-12") and every
# previously cached score invalidates.
MODEL_VERSION_ENV = "EVOLVE_MODEL_VERSION"

# Alternative to the --fresh CLI flag: EVOLVE_FRESH=1 forces every LLM call
# live and ignores the holdout score cache (verification runs).
FRESH_ENV = "EVOLVE_FRESH"

# ── GEPA-phase request-cache guard (t_d56b1bdf) ─────────────────────────
# The Aug 2026 pipeline-verification no-op chain (08-09 @0.662, 08-14
# @0.434, 08-18 @0.440) shared one signature: fresh_run=false, live_calls=0,
# GEPA rollouts at ~20-50/s (cache speed). Root cause: GEPA's trajectory is
# deterministic given a fixed baseline — the reflective dataset, the
# proposals, and the candidate evals are byte-identical every run — so the
# persistent dspy request cache (~/.dspy_cache) replays the SAME candidate
# evals from EARLIER runs. The dspy cache key DOES include the full request
# (system prompt incl. the skill instructions — verified empirically); the
# blindness is cross-run replay of identical deterministic requests, not a
# missing key component. Fix: the GEPA phase (rollouts + reflections) ALWAYS
# runs with dspy's request cache disabled, so candidate evals are live by
# construction and can never be served from a prior run's cache. The holdout
# phase keeps its request cache (its versioned, program-text-aware score
# cache is the primary warm-run layer). --fresh / EVOLVE_FRESH=1 additionally
# ignores the holdout score cache (unchanged semantics).
GEPA_CACHE_DISABLED = True  # recorded in metrics.json as gepa_cache_disabled


def eval_model_version() -> str:
    """Model-version component for the holdout cache key (t_e3ae2041).

    Defaults to "unknown" (= unpinned). A pinned value (via
    EVOLVE_MODEL_VERSION) never collides with "unknown"-keyed entries, so
    pinning after a detected drift invalidates all previously cached scores
    for the model.
    """
    return os.environ.get(MODEL_VERSION_ENV, "unknown")


def _fresh_enabled(fresh_flag: bool) -> bool:
    """Resolve the fresh-run switch: --fresh CLI flag OR EVOLVE_FRESH=1."""
    return fresh_flag or os.environ.get(FRESH_ENV) == "1"


def _load_score_cache(cache_path: Path, fresh: bool) -> dict:
    """Load the persistent holdout score cache, or skip it on a fresh run.

    ``fresh`` (t_e3ae2041) forces live measurement: a verification run must
    not replay any cached score, even one written under the current
    versioned key. Returns {} when the file is absent, unparseable, or the
    run is fresh.
    """
    if fresh:
        return {}
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text())
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _holdout_cache_key(model: str, skill_hash: str, program: str,
                       task_input: str, sample_idx: int,
                       program_text: str = "", metric_version: str = "",
                       model_version: str = "",
                       expected_behavior: str = "") -> str:
    """Stable cache key for one holdout score.

    Includes the skill-body hash so a baseline change invalidates holdout
    scores (same semantics as the ~/.dspy_cache key), the model name so
    switching eval models never reuses stale scores, the PROGRAM TEXT
    hash so different evolved variants (or a revert to baseline) never
    reuse scores computed for an earlier candidate, and the FITNESS METRIC
    identity (t_abfbebb2) so scores computed by one metric definition are
    never replayed under another. Without the program text, the "evolved"
    label collided across candidates: gmail-monitor run 20260801_071004
    reported +0.065 improvement purely from a stale cache entry of an
    earlier candidate while the saved evolved file was byte-identical to
    baseline (has_diff=0). Without metric_version, the same collision
    happens across metric changes: the Aug 2026 holdout caches are full of
    keyword-overlap-fallback scores (verbosity-rewarding), and replaying
    them under the embedding metric would silently reproduce the exact
    mislabeling this fix removes.

    t_e3ae2041: the key additionally carries the metric VERSION (metric
    implementation + embedding model id) and the eval MODEL VERSION, so a
    metric change OR a model change invalidates stale entries. The leading
    schema tag makes future schema bumps explicit.

    t_eb2bf109 (schema v3): the key ALSO carries expected_behavior. The
    dataset rebuild rewrote every rubric while keeping many task_inputs
    identical, so a task_input-only key would replay OLD-rubric scores
    under the NEW dataset (the exact stale-score class this repo fought in
    t_abfbebb2 / t_e3ae2041). A rubric-content change now invalidates every
    affected entry.
    """
    text_hash = hashlib.md5((program_text or "").encode("utf-8")).hexdigest()[:12]
    raw = (f"{HOLDOUT_CACHE_KEY_SCHEMA}|{model}|{skill_hash}|{program}|"
           f"{text_hash}|{metric_version}|{model_version}|{task_input}|"
           f"{expected_behavior}|{sample_idx}")
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def evaluate_holdout(
    holdout_examples,
    baseline_module,
    optimized_module,
    *,
    lm: Optional[dspy.LM] = None,
    samples: int = 3,
    metric=skill_fitness_metric,
    pair_metric=None,
    max_budget_seconds: Optional[float] = None,
    score_cache: Optional[dict] = None,
    cache_key=None,
    num_threads: int = 1,
) -> dict:
    """Score baseline vs optimized on the holdout set within a wall-clock budget.

    Replaces the previous unbounded holdout loop (24 examples x 3 samples x
    2 programs = 144 LLM calls, the last and largest phase of a run). When
    ``max_budget_seconds`` is set, the loop stops early and returns the scores
    gathered so far with ``budget_exceeded=True`` — a PARTIAL result the
    caller can report instead of the gtimeout wrapper killing the process.

    ``num_threads`` > 1 runs the uncached LLM calls through a
    ThreadPoolExecutor (t_e94c1411): cold holdout drops from ~107s
    sequential to ~35s at 4 threads. Same graceful-cancel semantics: on
    budget expiry pending futures are cancelled and in-flight calls finish
    (bounded by the per-call timeout).

    When ``score_cache`` + ``cache_key`` are provided, scores are memoized per
    (program, example, sample): warm runs with an unchanged (model, skill)
    pair make zero LLM calls in this phase.

    Returns dict with baseline_scores / evolved_scores (median-aggregated per
    example, complete examples only), examples_evaluated / examples_total,
    budget_exceeded, cache_hits, calls_made.

    ``pair_metric`` (H4, t_5d182d20): when set, each sample runs BOTH
    programs on the example and scores them with an LLM-judge PAIR metric
    (e.g. judge_pair_metric) instead of scoring each program independently.
    The baseline is recorded as 0.0 and the pair verdict (+1/0/-1) as the
    evolved score, so the median aggregation and the paired deltas in
    noise_aware_acceptance work unchanged. The judge's presentation order
    is randomized per example (candidate first on even indices) to cancel
    position bias. Pair scoring never touches the holdout score cache.
    """
    score_cache = score_cache if score_cache is not None else {}
    results = {"baseline": [], "evolved": []}
    cache_hits = 0
    calls_made = 0
    budget_exceeded = False
    evaluated = 0
    start = time.monotonic()

    def _remaining() -> float:
        if max_budget_seconds is None:
            return float("inf")
        return max_budget_seconds - (time.monotonic() - start)

    # Gather cached scores and build the uncached task list up front so the
    # LLM calls can run in PARALLEL (t_e94c1411): a cold holdout is 13 ex x
    # 2 programs x 3 samples = 78 sequential calls (~107s at deepseek-chat
    # latency) — the second-largest phase after GEPA. With num_threads=4 a
    # cold holdout drops to ~35s; a fully-cached holdout still makes zero
    # calls and returns instantly.
    sample_scores: dict = {}  # (ex_idx, program) -> {sample_i: score}
    tasks = []                # (ex_idx, program, sample_i, cache_key)
    modules = {"baseline": baseline_module, "evolved": optimized_module}
    if pair_metric is not None:
        # Pair-verdict path (H4, t_5d182d20): one task per (example, sample)
        # runs BOTH programs and the judge pair metric. The baseline is
        # recorded as 0.0 and the verdict as the evolved score, so the
        # existing median aggregation and noise_aware_acceptance deltas
        # (verdict - 0) work unchanged. Order randomization: the candidate
        # is presented FIRST on even example indices, baseline first on odd,
        # to cancel judge position bias (H3 measured -0.0133 order drift).
        for ex_idx in range(len(holdout_examples)):
            for sample_i in range(samples):
                tasks.append((ex_idx, "pair", sample_i, None))
    else:
        for ex_idx, ex in enumerate(holdout_examples):
            for program in ("baseline", "evolved"):
                for sample_i in range(samples):
                    key = cache_key(ex, program, sample_i) if cache_key else None
                    if key is not None and key in score_cache:
                        sample_scores.setdefault((ex_idx, program), {})[sample_i] = score_cache[key]
                        cache_hits += 1
                    else:
                        tasks.append((ex_idx, program, sample_i, key))

    def _call(task):
        ex_idx, program, sample_i, _key = task
        ex = holdout_examples[ex_idx]
        if pair_metric is not None:
            # Pair path: run BOTH programs, then the judge pair metric.
            if lm is not None:
                with dspy.context(lm=lm):
                    base_pred = modules["baseline"](task_input=ex.task_input)
                    cand_pred = modules["evolved"](task_input=ex.task_input)
            else:
                base_pred = modules["baseline"](task_input=ex.task_input)
                cand_pred = modules["evolved"](task_input=ex.task_input)
            return pair_metric(ex, base_pred, cand_pred, lm=lm,
                               candidate_first=(ex_idx % 2 == 0))
        module = modules[program]
        # dspy.context is set INSIDE the worker so it applies in the worker
        # thread (contextvars do not propagate into ThreadPoolExecutor).
        if lm is not None:
            with dspy.context(lm=lm):
                pred = module(task_input=ex.task_input)
        else:
            pred = module(task_input=ex.task_input)
        return metric(ex, pred)

    def _record(task, score) -> None:
        ex_idx, program, sample_i, key = task
        if program == "pair":
            sample_scores.setdefault((ex_idx, "baseline"), {})[sample_i] = 0.0
            sample_scores.setdefault((ex_idx, "evolved"), {})[sample_i] = score
            return
        sample_scores.setdefault((ex_idx, program), {})[sample_i] = score
        if key is not None:
            score_cache[key] = score

    if tasks and num_threads > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=num_threads, thread_name_prefix="holdout") as pool:
            futures = {pool.submit(_call, t): t for t in tasks}
            # Consume in submission order; on budget expiry stop WAITING on
            # new results and cancel whatever hasn't started. In-flight calls
            # (<= num_threads, each bounded by the per-call 60s timeout)
            # finish during pool shutdown — a bounded, graceful overshoot.
            for fut, task in futures.items():
                if _remaining() <= 0:
                    budget_exceeded = True
                    for f in futures:
                        f.cancel()
                    break
                _record(task, fut.result())
                calls_made += 1
    else:
        for task in tasks:
            if _remaining() <= 0:
                budget_exceeded = True
                break
            _record(task, _call(task))
            calls_made += 1

    # Median aggregation (smooths LLM stochasticity; baseline variance was
    # 5x larger than plausible improvements with 1 sample). An example's
    # medians are committed ONLY when BOTH its phases have every sample —
    # appending the baseline without its evolved partner produced mismatched
    # list lengths and a biased improvement estimate on the partial-result
    # path (t_58d11de6). Cache-warmed samples count toward completeness.
    for ex_idx in range(len(holdout_examples)):
        b = sample_scores.get((ex_idx, "baseline"), {})
        e = sample_scores.get((ex_idx, "evolved"), {})
        if len(b) < samples or len(e) < samples:
            continue  # incomplete example — commit neither phase
        b_sorted = sorted(b.values())
        e_sorted = sorted(e.values())
        results["baseline"].append(b_sorted[len(b_sorted) // 2])
        results["evolved"].append(e_sorted[len(e_sorted) // 2])
        evaluated += 1

    return {
        "baseline_scores": results["baseline"],
        "evolved_scores": results["evolved"],
        "examples_evaluated": evaluated,
        "examples_total": len(holdout_examples),
        "budget_exceeded": budget_exceeded,
        "cache_hits": cache_hits,
        "calls_made": calls_made,
    }


# ── In-process budget watchdog (t_316c92c4) ──────────────────────────────
# The cron harness wraps evolution in `gtimeout 600` (cron-evolve.sh) and
# SIGKILLs on expiry with NO output — verified failure: a cold-cache GEPA
# phase consumed 439s of the 480s budget (141 rollouts x 4.14s), leaving the
# holdout phase 71s and the process killed mid-call. Guards, outermost first:
# (a) this watchdog, which exits just BEFORE gtimeout with a partial
# checkpoint and the SAME exit code (124) so the cron harness auto-retries
# (and ~/.dspy_cache makes the retry warm/fast), (b) the GEPA-phase wall-clock
# stopper below (t_e94c1411) — gepa.optimize accepts stop_callbacks via
# dspy.GEPA(gepa_kwargs=...), so the optimizer loop IS hookable on dspy
# 3.2.1+: at the time budget it stops gracefully and returns the best
# candidate found so far instead of burning the whole run, and (c) holdout
# skip + headroom below.
BUDGET_EXIT_CODE = 124                # same as gtimeout: cron auto-retries
WATCHDOG_LEAD_SECONDS = 10            # exit before gtimeout fires, checkpoint first
HOLDOUT_SKIP_THRESHOLD_SECONDS = 60   # below this remaining budget: skip holdout
HOLDOUT_HEADROOM_SECONDS = 30         # reserve for metrics/report write after holdout


def write_checkpoint(checkpoint: dict, path: Path) -> None:
    """Persist the budget checkpoint dict (best-effort; never crash the run)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(checkpoint, indent=2))
    except OSError as e:
        console.print(f"[yellow]⚠ Could not write budget checkpoint: {e}[/yellow]")


def start_budget_watchdog(max_budget: int, checkpoint: dict, checkpoint_path: Path) -> threading.Thread:
    """Daemon that terminates the process at max_budget with a partial checkpoint.

    Exits at ``max_budget - WATCHDOG_LEAD_SECONDS`` with exit code
    ``BUDGET_EXIT_CODE`` (124, matching gtimeout) so cron-evolve.sh treats it
    as a timeout and auto-retries — but the checkpoint and the incremental
    ~/.dspy_cache writes survive, making the retry warm and fast instead of a
    zero-output SIGKILL. The checkpoint dict is updated by evolve() at phase
    boundaries (dataset / gepa / validate / holdout).
    """

    def _watch() -> None:
        time.sleep(max(1, max_budget - WATCHDOG_LEAD_SECONDS))
        checkpoint["timed_out"] = True
        write_checkpoint(checkpoint, checkpoint_path)
        os._exit(BUDGET_EXIT_CODE)

    t = threading.Thread(target=_watch, daemon=True, name="budget-watchdog")
    t.start()
    return t


class GepaTimeStop:
    """Wall-clock stopper for the GEPA phase with a ``fired`` flag (t_e94c1411).

    Same protocol as ``gepa.utils.stop_condition.TimeoutStopCondition``
    (callable taking a GEPAState, returning bool) but records WHEN it fired
    so the run can report a graceful early stop in metrics instead of it
    being indistinguishable from a completed optimization. Passed to GEPA via
    ``dspy.GEPA(gepa_kwargs={"stop_callbacks": ...})`` — gepa.optimize checks
    stoppers between iterations and returns the best candidate so far.
    """

    def __init__(self, timeout_seconds: float):
        self.timeout_seconds = timeout_seconds
        self.start_time = time.time()
        self.fired = False

    def __call__(self, gepa_state) -> bool:
        if time.time() - self.start_time > self.timeout_seconds:
            self.fired = True
            return True
        return False


def evolve(
    skill_name: str,
    iterations: int = 10,
    eval_source: str = "synthetic",
    dataset_path: Optional[str] = None,
    optimizer_model: str = "openai/gpt-4.1",
    eval_model: str = "openai/gpt-4.1-mini",
    hermes_repo: Optional[str] = None,
    run_tests: bool = False,
    dry_run: bool = False,
    seed: Optional[int] = None,
    max_budget: int = DEFAULT_MAX_BUDGET_SECONDS,
    holdout_samples: int = 3,
    num_threads: int = DEFAULT_GEPA_NUM_THREADS,
    gepa_time_budget: Optional[int] = None,
    acceptance_sigma_multiple: Optional[float] = None,
    fresh: bool = False,
):
    """Main evolution function — orchestrates the full optimization loop.

    ``fresh`` (t_e3ae2041) forces live measurement for verification runs:
    the holdout score cache is ignored (no replay of any cached score) and
    every LLM call — dataset gen, GEPA reflections, holdout — is live.
    Also enabled by EVOLVE_FRESH=1. The versioned holdout score cache is
    still WRITTEN after a fresh run (it repopulates with live values under
    the current key).

    Independent of ``fresh`` (t_d56b1bdf): the GEPA phase (rollouts +
    reflections) ALWAYS runs with dspy's request cache disabled, so
    candidate evals are live by construction. ``fresh`` only additionally
    disables the holdout-phase request cache and the versioned score cache.
    """
    _seed = seed if seed is not None else 42
    run_start = time.time()
    fresh = _fresh_enabled(fresh)

    # ── LLM cost accounting (t_686b72e6) ──────────────────────────────
    # Register BEFORE any LLM call so every live completion in the process
    # (dataset gen, GEPA rollouts/reflections, holdout) is counted. The
    # measured token usage lands in metrics.json as cost_usd_measured;
    # without the callback the pipeline falls back to a documented estimate.
    usage_tracker = UsageTracker()
    usage_captured = register_usage_tracker(usage_tracker)
    if usage_captured:
        console.print("  Cost accounting: capturing real LLM token usage (litellm success callback)")
    else:
        console.print(
            "[yellow]  Cost accounting: litellm usage callback unavailable — "
            "cost will be a documented estimate[/yellow]"
        )

    # Budget watchdog: exits 10s before the cron gtimeout with a partial
    # checkpoint and exit 124 (timeout-compatible → cron auto-retries).
    checkpoint_path = Path("output") / skill_name / "budget_checkpoint.json"
    checkpoint = {
        "skill": skill_name,
        "phase": "start",
        "started_at": datetime.now().isoformat(),
        "max_budget_seconds": max_budget,
        "timed_out": False,
    }
    start_budget_watchdog(max_budget, checkpoint, checkpoint_path)

    config = EvolutionConfig(
        iterations=iterations,
        optimizer_model=optimizer_model,
        eval_model=eval_model,
        judge_model=eval_model,  # Use same model for dataset generation
        run_pytest=run_tests,
    )
    if seed is not None:
        config.random_seed = seed
    if hermes_repo:
        config.hermes_agent_path = Path(hermes_repo)

    # ── 1. Find and load the skill ──────────────────────────────────────
    console.print(f"\n[bold cyan]🧬 Hermes Agent Self-Evolution[/bold cyan] — Evolving skill: [bold]{skill_name}[/bold]\n")

    skill_path = find_skill(skill_name, config.hermes_agent_path)
    if not skill_path:
        console.print(f"[red]✗ Skill '{skill_name}' not found in {config.hermes_agent_path / 'skills'}[/red]")
        sys.exit(1)

    skill = load_skill(skill_path)
    console.print(f"  Loaded: {skill_path.relative_to(config.hermes_agent_path)}")
    console.print(f"  Name: {skill['name']}")
    console.print(f"  Size: {len(skill['raw']):,} chars")
    console.print(f"  Description: {skill['description'][:80]}...")

    # ── Metric precondition (t_abfbebb2) ─────────────────────────────────
    # The semantic metric must run REAL embeddings. Before 2026-08-16 a
    # missing sentence-transformers silently degraded skill_fitness_metric
    # to the keyword-overlap fallback (verbosity-rewarding), so EVERY score
    # in EVERY run was produced by a different metric than the one recorded
    # — and the holdout cache stored those fallback scores. Fail fast with
    # an install hint before spending any budget; also load the scorer now
    # (downloads the model once) so the first GEPA rollout doesn't stall on
    # it. ``metric_id`` feeds the holdout cache key and metrics.json.
    try:
        metric_id = current_metric_id()
    except FitnessMetricError as e:
        console.print(f"[red]✗ {e}[/red]")
        sys.exit(EXIT_GENERIC)
    console.print(f"  Fitness metric: [bold]{metric_id}[/bold]")
    # t_e3ae2041: the versioned cache-key components. metric_cache_key_version
    # = metric implementation version + embedding model id; model_version =
    # operator pin (EVOLVE_MODEL_VERSION) or "unknown". Both ride in every
    # holdout cache key and are recorded in metrics.json.
    metric_cache_key_version = metric_cache_component()
    model_version = eval_model_version()
    if fresh:
        console.print(
            "[yellow]⚠ FRESH RUN — holdout score cache ignored and dspy request "
            "cache disabled; every LLM call will be live (t_e3ae2041)[/yellow]"
        )
    if GEPA_CACHE_DISABLED:
        console.print(
            "  GEPA-phase request cache disabled (t_d56b1bdf): candidate "
            "rollouts + reflections will be live — no cross-run replay"
        )

    if dry_run:
        console.print(f"\n[bold green]DRY RUN — setup validated successfully.[/bold green]")
        console.print(f"  Would generate eval dataset (source: {eval_source})")
        console.print(f"  Would run GEPA optimization ({iterations} iterations)")
        console.print(f"  Would validate constraints and create PR")
        return

    # ── 2. Build or load evaluation dataset ─────────────────────────────
    console.print(f"\n[bold]Building evaluation dataset[/bold] (source: {eval_source})")

    if eval_source == "golden" and dataset_path:
        dataset = GoldenDatasetLoader.load(Path(dataset_path))
        console.print(f"  Loaded golden dataset: {len(dataset.all_examples)} examples")
    elif eval_source == "sessiondb":
        save_path = Path(dataset_path) if dataset_path else Path("datasets") / "skills" / skill_name
        dataset = build_dataset_from_external(
            skill_name=skill_name,
            skill_text=skill["raw"],
            sources=["claude-code", "copilot", "hermes"],
            output_path=save_path,
            model=eval_model,
        )
        if not dataset.all_examples:
            console.print("[red]✗ No relevant examples found from session history[/red]")
            sys.exit(1)
        console.print(f"  Mined {len(dataset.all_examples)} examples from session history")
    elif eval_source == "synthetic":
        builder = SyntheticDatasetBuilder(config)
        save_path = Path("datasets") / "skills" / skill_name

        def _generate():
            return builder.generate(
                artifact_text=skill["raw"],
                artifact_type="skill",
                seed=_seed,
            )

        dataset = EvalDataset.load_or_generate(
            path=save_path,
            generator_fn=_generate,
            seed=_seed,
        )
        console.print(f"  Dataset: {len(dataset.all_examples)} examples (source: synthetic, seed={_seed})")
        console.print(f"  Saved to {save_path}/")
    elif dataset_path:
        dataset = EvalDataset.load(Path(dataset_path))
        console.print(f"  Loaded dataset: {len(dataset.all_examples)} examples")
    else:
        console.print("[red]✗ Specify --dataset-path or use --eval-source synthetic[/red]")
        sys.exit(1)

    console.print(f"  Split: {len(dataset.train)} train / {len(dataset.val)} val / {len(dataset.holdout)} holdout")

    # ── 3. Validate constraints on baseline ─────────────────────────────
    console.print(f"\n[bold]Validating baseline constraints[/bold]")
    validator = ConstraintValidator(config)
    # Validate the FULL artifact (frontmatter + body), not just the body —
    # the body-only check made skill_structure fail on every baseline
    # (false negative, harmless "proceeding anyway" warning) and was
    # asymmetric with the evolved check below.
    baseline_constraints = validator.validate_all(skill["raw"], "skill")
    all_pass = True
    for c in baseline_constraints:
        icon = "✓" if c.passed else "✗"
        color = "green" if c.passed else "red"
        console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
        if not c.passed:
            all_pass = False

    if not all_pass:
        console.print("[yellow]⚠ Baseline skill has constraint violations — proceeding anyway[/yellow]")

    # ── 4. Set up DSPy + GEPA optimizer ─────────────────────────────────
    console.print(f"\n[bold]Configuring optimizer[/bold]")
    console.print(f"  Optimizer: GEPA ({iterations} iterations)")
    console.print(f"  Optimizer model: {optimizer_model}")
    console.print(f"  Eval model: {eval_model}")

    # Configure DSPy — bounded per-call timeout/retries so a single stalled
    # API call can't blow the whole 480s budget (litellm default timeout is
    # 600s; dspy default num_retries is 8).
    #
    # t_d56b1bdf: TWO eval LMs. gepa_lm runs the GEPA phase (rollouts +
    # reflections) with dspy's request cache DISABLED, always — candidate
    # evals must never be served from the persistent ~/.dspy_cache (the
    # Aug 2026 no-op chain replayed identical deterministic requests from
    # earlier runs). holdout_lm keeps cache=not fresh for the holdout phase
    # so warm runs still replay the versioned score cache (the primary
    # layer) and get within-run request dedup.
    gepa_lm = make_lm(eval_model, cache=False)
    holdout_lm = make_lm(eval_model, cache=not fresh)
    dspy.configure(lm=gepa_lm)

    # Create the baseline skill module
    baseline_module = SkillModule(skill["body"])

    # Prepare DSPy examples
    trainset = dataset.to_dspy_examples("train")
    valset = dataset.to_dspy_examples("val")

    # ── 5. Run GEPA optimization ────────────────────────────────────────
    console.print(f"\n[bold cyan]Running GEPA optimization ({iterations} iterations)...[/bold cyan]\n")

    start_time = time.time()
    checkpoint["phase"] = "gepa"
    write_checkpoint(checkpoint, checkpoint_path)

    # GEPA requires 5-arg metric: (gold, pred, trace, pred_name, pred_trace)
    def gepa_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        score = skill_fitness_metric(gold, pred, trace)
        # Compactness + section-anchor pressure (esc-20260803-041142-7c0d,
        # t_ad534cdc, t_a9db0342, t_25acb352): penalize candidates whose body
        # grows past the soft cap (so GEPA stops proposing bloated variants
        # that the growth_limit gate would reject anyway — gmail-monitor
        # +259.3% growth tripped the +100% hard cap twice) and candidates
        # that drop baseline sections (the semantic metric cannot see
        # structural drift). The live candidate body rides on the prediction
        # (SkillModule.forward attaches pred.skill_text); the baseline body
        # is captured in the closure. BOTH penalties are per-CANDIDATE costs
        # and GEPA SUMS the metric over its valset/subsample, so the helper
        # divides by n_val — applying them raw per example multiplied them
        # by the valset size and vetoed every candidate (t_a9db0342: 16/17
        # gmail-monitor candidates; t_ad534cdc run 3: all 17).
        candidate_text = getattr(pred, "skill_text", "") or ""
        deduction = gepa_penalty_deduction(
            candidate_text,
            skill["body"],
            config,
            len(valset),
            frontmatter=skill["frontmatter"],
        )
        score = max(0.0, score - deduction)

        # Length-budget feedback for GEPA's reflection prompt (t_25acb352).
        # The metric's returned feedback is rendered into every reflection
        # minibatch under "## Feedback", so an over-budget candidate makes
        # the optimizer's NEXT proposal explicitly shorter. The Aug 6
        # recurrence showed the numeric penalty alone was ~6.5x too weak
        # against GEPA's summed raw gain — the optimizer needs to SEE the
        # budget violation, not just absorb it as a score delta.
        feedback = _gepa_length_budget_feedback(
            candidate_text, skill["body"], config,
            frontmatter=skill["frontmatter"],
        )
        return dspy.Prediction(score=score, feedback=feedback)

    # Defaults for the MIPROv2 fallback path (no GEPA stopper there).
    gepa_budget: Optional[int] = None
    gepa_stopper: Optional[GepaTimeStop] = None
    size_proposer: Optional[SizeCappedInstructionProposer] = None
    margin_recorder: Optional[AcceptanceMarginRecorder] = None
    try:
        # t_e94c1411: parallel rollouts + graceful GEPA-phase time stop.
        # Root cause of the recurring cron timeouts: GEPA's rollouts are
        # sequential LLM calls with ~3x time-of-day latency variance
        # (1.3s-4.2s/call on deepseek-chat) — 5 iterations = 185 rollouts =
        # up to ~780s on a slow day, over the 600s wrapper. num_threads
        # parallelizes the independent rollout evaluations (worst case
        # 185 x 4.2s / 4 ~= 195s); the stopper ends the optimization phase
        # gracefully at the time budget, keeping the best candidate found
        # so far and leaving GEPA_TIME_BUDGET_RESERVE_SECONDS for
        # validate + holdout + report.
        gepa_budget = gepa_time_budget or min(
            DEFAULT_GEPA_TIME_BUDGET_SECONDS,
            max(120, max_budget - GEPA_TIME_BUDGET_RESERVE_SECONDS),
        )
        gepa_stopper = GepaTimeStop(gepa_budget)

        # t_efc5a4be, change 1: acceptance/reflection minibatches come from
        # the VALSET, not the trainset — the harness judges candidates on the
        # valset (growth waiver) and holdout (deploy), so a candidate that
        # wins its acceptance minibatch must be winning on the split that
        # actually gates deployment (gmail-monitor: +0.058 train / -0.012 val).
        gepa_trainset = valset if GEPA_ACCEPTANCE_MINIBATCH_SOURCE == "valset" else trainset
        # t_efc5a4be, change 2 + t_25833986: minibatch 5 -> 12 (full valset).
        # On 3-example minibatch SUMS the noise floor was ~0.108 — at/above 3
        # of the 6 raw rejection margins in pipeline-verification 20260807_120902,
        # so the optimizer could not tell a real improvement from noise. The
        # 5-example size still let candidates win a subsample while regressing
        # on the n=13 deploy gate (short-form-video 20260816_001107: iter-2
        # accepted +0.04 on minibatch, mean_delta -0.061 at the gate), so the
        # acceptance minibatch now covers the FULL valset — same sample the
        # harness scores candidates on (valset Pareto) and the deploy gate's
        # closest analog before the holdout.
        minibatch_size = min(DEFAULT_GEPA_MINIBATCH_SIZE, len(gepa_trainset))

        # t_efc5a4be, change 4: hard-prevent over-cap candidates BEFORE
        # evaluation — repair once with explicit size-violation feedback,
        # then reject the proposal (zero rollout cost) instead of burning
        # budget on candidates the growth gate makes undeployable.
        size_proposer = SizeCappedInstructionProposer(
            baseline_body=skill["body"],
            config=config,
            frontmatter=skill["frontmatter"],
        )
        # Per-candidate acceptance margins land in metrics.json
        # (candidate_margins) as the live evidence for the 2-sigma gate.
        margin_recorder = AcceptanceMarginRecorder()
        console.print(
            f"  GEPA budget: {gepa_budget}s wall-clock stop, "
            f"{num_threads} parallel rollout threads, "
            f"minibatch {minibatch_size} from {GEPA_ACCEPTANCE_MINIBATCH_SOURCE}"
        )
        optimizer = dspy.GEPA(
            metric=gepa_metric,
            reflection_lm=gepa_lm,
            max_full_evals=iterations,
            num_threads=num_threads,
            reflection_minibatch_size=minibatch_size,
            instruction_proposer=size_proposer,
            gepa_kwargs={
                "stop_callbacks": gepa_stopper,
                "callbacks": [margin_recorder],
            },
        )

        # Pass the FROZEN valset to GEPA. Without it GEPA warns "No valset
        # provided; Using trainset as valset" and overfits its candidate
        # selection to the train split — while the harness judges candidates
        # on the valset (growth waiver) and holdout (deploy decision). That
        # misalignment is what made gmail-monitor's outcome stochastic:
        # GEPA kept proposing a monitor-focused rewrite that scored +0.058 on
        # the trainset but -0.012 on the valset (it silently dropped the
        # send-email section), so pass/fail flipped with the GEPA trajectory.
        # Selecting on the same valset the harness measures keeps the
        # optimizer's target and the guardrail's target consistent.
        optimized_module = optimizer.compile(
            baseline_module,
            trainset=gepa_trainset,
            valset=valset,
        )
    except Exception as e:
        # Fall back to MIPROv2 if GEPA isn't available in this DSPy version
        console.print(f"[yellow]GEPA not available ({e}), falling back to MIPROv2[/yellow]")
        optimizer = dspy.MIPROv2(
            metric=skill_fitness_metric,
            auto="light",
        )
        optimized_module = optimizer.compile(
            baseline_module,
            trainset=trainset,
            valset=valset,
        )

    elapsed = time.time() - start_time
    console.print(f"\n  Optimization completed in {elapsed:.1f}s")
    gepa_stopped_early = bool(gepa_stopper and gepa_stopper.fired)
    if gepa_stopped_early:
        console.print(
            f"  [yellow]⏱ GEPA stopped gracefully at the {gepa_budget}s "
            f"wall-clock budget — using best candidate found so far[/yellow]"
        )
    checkpoint["phase"] = "validate"
    checkpoint["elapsed_seconds"] = round(time.time() - run_start, 1)
    checkpoint["gepa_stopped_early"] = gepa_stopped_early
    write_checkpoint(checkpoint, checkpoint_path)

    # ── 6. Extract evolved skill text ───────────────────────────────────
    # The optimized module's instructions contain the evolved skill text
    # (May be overridden by the baseline-score guard in step 8b if the
    # optimizer produced params worse than the default baseline)
    evolved_body = optimized_module.skill_text
    evolved_full = reassemble_skill(skill["frontmatter"], evolved_body)

    # ── 7. Validate evolved skill ───────────────────────────────────────
    console.print(f"\n[bold]Validating evolved skill[/bold]")
    # Validate the full artifact (frontmatter + body), always against the
    # baseline BODY. (The old conditional compared the evolved artifact to
    # itself when frontmatter was missing — a false pass.) The growth gate
    # compares BODY-vs-BODY via growth_text: the static frontmatter must not
    # inflate the growth ratio, or a real improvement gets rejected just
    # past the hard cap (gmail-monitor: +100.5% full-vs-body vs +69.8%
    # body-vs-body, hard cap +100%).
    evolved_constraints = validator.validate_all(
        evolved_full,
        "skill",
        baseline_text=skill["body"],
        growth_text=evolved_body,
    )
    all_pass = True
    for c in evolved_constraints:
        icon = "✓" if c.passed else "✗"
        color = "green" if c.passed else "red"
        console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
        if not c.passed:
            all_pass = False

    # Growth-only failure → quality waiver check. The growth gate rejects
    # bloated candidates, but a candidate that grows past the soft cap may
    # still be worth deploying when the extra size buys a material valset
    # improvement (config.growth_waiver_min_improvement) and stays under the
    # hard cap. Measure the improvement, then re-validate with it.
    if not all_pass:
        failed = [c for c in evolved_constraints if not c.passed]
        growth_failed = [c for c in failed if c.constraint_name == "growth_limit"]
        if len(failed) == 1 and len(growth_failed) == 1:
            console.print("[yellow]  Growth gate exceeded — measuring valset improvement for a waiver...[/yellow]")
            improvement_est = estimate_improvement(
                baseline_module,
                optimized_module,
                valset,
                skill_fitness_metric,
                lm=gepa_lm,
            )
            console.print(
                f"  Valset improvement vs baseline: {improvement_est:+.3f} "
                f"(waiver needs >= {config.growth_waiver_min_improvement:+.3f})"
            )
            evolved_constraints = validator.validate_all(
                evolved_full,
                "skill",
                baseline_text=skill["body"],
                growth_text=evolved_body,
                improvement=improvement_est,
            )
            all_pass = True
            for c in evolved_constraints:
                icon = "✓" if c.passed else "✗"
                color = "green" if c.passed else "red"
                console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
                if not c.passed:
                    all_pass = False

    if not all_pass:
        # Name the failing constraint(s) in the marker line itself — a bare
        # "constraints FAILED" left the failure tracker and escalation
        # tickets with no actionable detail (t_0106aca8). cron-evolve.sh
        # greps the substring "Evolved skill FAILED constraints" — keep it.
        failure_summary = format_failed_constraints(evolved_constraints)
        failed_names = ", ".join(
            c.constraint_name for c in evolved_constraints if not c.passed
        )
        console.print(f"[red]✗ Evolved skill FAILED constraints ({failed_names}) — not deploying[/red]")
        console.print(f"[red]  → {failure_summary}[/red]")
        # Still save for inspection (FD-exhaustion-safe write: the original
        # 'error 1' crashed here on OSError 24 and got mislabeled as an API
        # error by the cron wrapper). Write BOTH a top-level marker AND a
        # timestamped dir containing the baseline + failed variant so the
        # cron pipeline can diff the CURRENT run's artifacts. Previously the
        # failure path wrote only evolved_FAILED.md, so cron-evolve.sh's
        # find fell back to the stale previous run's identical
        # baseline/evolved pair → has_diff=0 even though the evolved text
        # genuinely differs from baseline (gmail-monitor ticket).
        output_path = Path("output") / skill_name / "evolved_FAILED.md"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_text_guarded(output_path, evolved_full, "failed variant")
        console.print(f"  Saved failed variant to {output_path}")

        fail_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fail_dir = Path("output") / skill_name / fail_ts
        fail_dir.mkdir(parents=True, exist_ok=True)
        write_text_guarded(fail_dir / "baseline_skill.md", skill["raw"], "baseline skill")
        write_text_guarded(fail_dir / "evolved_FAILED.md", evolved_full, "failed variant")
        write_text_guarded(
            fail_dir / "metrics.json",
            json.dumps({
                "skill_name": skill_name,
                "timestamp": fail_ts,
                "iterations": iterations,
                "optimizer_model": optimizer_model,
                "eval_model": eval_model,
                "constraints_passed": False,
                # Name the failing constraint(s) machine-readably, and record
                # the FULL-artifact sizes the size_limit gate actually
                # measures — the body-only sizes understated the gate-relevant
                # size by the frontmatter (~3.2K on task-orchestrator run
                # 20260807_001947: reported 17298, gate measured 20501).
                "failed_constraints": [
                    c.constraint_name for c in evolved_constraints if not c.passed
                ],
                "constraint_failures": failure_summary,
                "constraints": [
                    {"name": c.constraint_name, "passed": c.passed, "message": c.message}
                    for c in evolved_constraints
                ],
                "baseline_size": len(skill["body"]),
                "evolved_size": len(evolved_body),
                "baseline_full_size": len(skill["raw"]),
                "evolved_full_size": len(evolved_full),
                "elapsed_seconds": round(time.time() - run_start, 1),
                # t_686b72e6: real LLM token usage + auditable cost (measured
                # tokens x PRICE table; duration formula as labeled fallback).
                **build_cost_accounting_metrics(
                    usage_tracker, usage_captured,
                    time.time() - run_start, 0,
                ),
            }, indent=2),
            "failure metrics",
        )
        console.print(f"  Saved failed variant + baseline to {fail_dir}/")
        return

    # ── 8. Evaluate on holdout set (budget-guarded + score-cached) ──────
    holdout_examples = dataset.to_dspy_examples("holdout")
    remaining = max_budget - (time.time() - run_start)
    checkpoint["phase"] = "holdout"
    checkpoint["remaining_seconds"] = round(remaining, 1)
    write_checkpoint(checkpoint, checkpoint_path)

    if remaining < HOLDOUT_SKIP_THRESHOLD_SECONDS:
        # Not enough budget left for a meaningful holdout (cold-cache cost is
        # ~2 x samples x 1.5s per example). Finish cleanly: keep the baseline
        # and report a partial (skipped) result instead of dying at 480s.
        console.print(
            f"\n[yellow]⚠ Only {remaining:.0f}s of the {max_budget}s budget remains — "
            f"skipping holdout eval to finish cleanly. Keeping baseline; no "
            f"improvement claim made.[/yellow]"
        )
        holdout_result = {
            "baseline_scores": [], "evolved_scores": [],
            "examples_evaluated": 0, "examples_total": len(holdout_examples),
            "budget_exceeded": True, "cache_hits": 0, "calls_made": 0,
            "skipped": True,
        }
        baseline_scores = holdout_result["baseline_scores"]
        evolved_scores = holdout_result["evolved_scores"]
        avg_baseline = 0.0
        avg_evolved = 0.0
        improvement = 0.0
        # Mirror the 8b guard: keep the original skill text (no evidence to deploy).
        evolved_body = skill["body"]
        evolved_full = skill["raw"]
    else:
        holdout_budget = max(0.0, remaining - HOLDOUT_HEADROOM_SECONDS)
        console.print(f"\n[bold]Evaluating on holdout set ({len(holdout_examples)} examples, {holdout_samples} samples each, {holdout_budget:.0f}s budget)[/bold]")

        # Persistent score cache (checkpointing for the 480s budget): keyed by
        # (cache-key schema, eval model+version, metric version, skill-body
        # hash, program, example, sample) so warm runs skip the 144-call
        # holdout phase entirely. The skill hash invalidates the cache when
        # the skill text changes (mirrors ~/.dspy_cache semantics); the
        # metric and model versions invalidate it when EITHER changes
        # (t_e3ae2041 — previously a model-version drift silently replayed
        # stale scores, 78/78 hits on run 20260816_160803). A fresh run
        # (--fresh / EVOLVE_FRESH=1) skips the load entirely.
        cache_path = Path("output") / skill_name / "holdout_scores.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        score_cache: dict = _load_score_cache(cache_path, fresh)
        skill_hash = hashlib.md5(skill["body"].encode("utf-8")).hexdigest()[:12]
        # evolved_body is set in step 6 (GEPA output); the 8b baseline guard
        # may revert it later, but the holdout measures exactly what ran.
        evolved_program_text = str(evolved_body)
        cache_key_fn = lambda ex, program, sample_i: _holdout_cache_key(
            eval_model, skill_hash, program,
            getattr(ex, "task_input", "") or "", sample_i,
            program_text=(
                skill["body"] if program == "baseline" else evolved_program_text
            ),
            metric_version=metric_cache_key_version,
            model_version=model_version,
            expected_behavior=getattr(ex, "expected_behavior", "") or "",
        )

        holdout_result = None
        try:
            holdout_result = evaluate_holdout(
                holdout_examples,
                baseline_module,
                optimized_module,
                lm=holdout_lm,
                samples=holdout_samples,
                metric=skill_fitness_metric,
                max_budget_seconds=holdout_budget,
                score_cache=score_cache,
                cache_key=cache_key_fn,
                num_threads=num_threads,
            )
        except SystemExit:
            raise
        except Exception as e:
            # The 'error 1' EMFILE crash hit this phase. Classify explicitly:
            # FD exhaustion → exit 2 with a hint; anything else → eval error.
            code, msg = classify_error(e)
            console.print(f"[red]✗ Holdout evaluation failed: {msg}[/red]")
            sys.exit(code)

        # Persist the score cache; a failure here must not kill an otherwise
        # successful run (worst case the next run pays the calls again).
        try:
            cache_path.write_text(json.dumps(score_cache))
        except OSError as e:
            console.print(f"[yellow]⚠ Could not persist holdout score cache: {e}[/yellow]")

        baseline_scores = holdout_result["baseline_scores"]
        evolved_scores = holdout_result["evolved_scores"]
        if holdout_result["budget_exceeded"]:
            console.print(
                f"[yellow]⚠ Holdout budget exhausted — returning PARTIAL result "
                f"({holdout_result['examples_evaluated']}/{holdout_result['examples_total']} "
                f"examples; {holdout_result['cache_hits']} cache hits, "
                f"{holdout_result['calls_made']} live calls)[/yellow]"
            )

        avg_baseline = sum(baseline_scores) / max(1, len(baseline_scores))
        avg_evolved = sum(evolved_scores) / max(1, len(evolved_scores))
        improvement = avg_evolved - avg_baseline

    # ── 8b. Baseline-score guard — never deploy params worse than baseline ──
    # Root cause: GEPA/MIPROv2 with few iterations (default 5) can converge to
    # a local minimum worse than the default DSPy parameters, causing regression.
    # This guard discards the optimizer's output when it underperforms the baseline,
    # keeping the original skill text as the "evolved" artifact.
    #
    # t_efc5a4be, change 6: noise-aware deploy gate. A positive improvement
    # that does not clear the 2-sigma noise floor of the paired mean
    # estimator (sigma=0.063 per-example, aggregated median-of-3 samples)
    # is indistinguishable from metric noise and is NOT deployed —
    # sub-noise-floor "improvements" used to ship as real gains.
    acceptance = noise_aware_acceptance(
        baseline_scores,
        evolved_scores,
        sigma_multiple=acceptance_sigma_multiple if acceptance_sigma_multiple is not None else ACCEPTANCE_SIGMA_MULTIPLE,
    )
    if improvement < 0:
        console.print(f"\n[yellow]⚠ Optimizer regressed ({improvement:+.3f}) — keeping baseline instead of deploying worse params[/yellow]")
        evolved_body = skill["body"]
        evolved_full = skill["raw"]
        # Update the metrics to reflect we kept the baseline
        avg_evolved = avg_baseline
        improvement = 0.0
        console.print("  → Saved original skill text as the deployed artifact (no regression deployed)")
    elif improvement > 0 and not acceptance["accepted"]:
        console.print(
            f"\n[yellow]⚠ Improvement {improvement:+.3f} is below the 2-sigma noise floor "
            f"({acceptance['margin']:.3f} at n={acceptance['n']}) — keeping baseline "
            f"(indistinguishable from metric noise)[/yellow]"
        )
        evolved_body = skill["body"]
        evolved_full = skill["raw"]
        avg_evolved = avg_baseline
        improvement = 0.0
        console.print("  → Saved original skill text as the deployed artifact (noise-gated)")
    # else: evolved_body/evolved_full already set in step 6 above

    # ── 9. Report results ───────────────────────────────────────────────
    table = Table(title="Evolution Results")
    table.add_column("Metric", style="bold")
    table.add_column("Baseline", justify="right")
    table.add_column("Evolved", justify="right")
    table.add_column("Change", justify="right")

    change_color = "green" if improvement > 0 else "red"
    table.add_row(
        "Holdout Score",
        f"{avg_baseline:.3f}",
        f"{avg_evolved:.3f}",
        f"[{change_color}]{improvement:+.3f}[/{change_color}]",
    )
    table.add_row(
        "Skill Size",
        f"{len(skill['body']):,} chars",
        f"{len(evolved_body):,} chars",
        f"{len(evolved_body) - len(skill['body']):+,} chars",
    )
    table.add_row("Time", "", f"{elapsed:.1f}s", "")
    table.add_row("Iterations", "", str(iterations), "")

    console.print()
    console.print(table)

    # ── 10. Save output ─────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("output") / skill_name / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save evolved skill / baseline / metrics (FD-exhaustion-safe writes)
    write_text_guarded(output_dir / "evolved_skill.md", evolved_full, "evolved skill")
    write_text_guarded(output_dir / "baseline_skill.md", skill["raw"], "baseline skill")

    # Save metrics
    metrics = {
        "skill_name": skill_name,
        "timestamp": timestamp,
        "iterations": iterations,
        "optimizer_model": optimizer_model,
        "eval_model": eval_model,
        "baseline_score": avg_baseline,
        "evolved_score": avg_evolved,
        "improvement": improvement,
        # t_abfbebb2: which fitness metric actually scored this run. The
        # keyword-overlap fallback is fatal now, so this is always the
        # embedding model id — recorded explicitly so a run can never again
        # claim one metric while having scored with another. Also carried in
        # the holdout cache key (metric_version) so a metric change
        # invalidates cached scores.
        "metric": metric_id,
        "metric_version": metric_id,
        # t_e3ae2041: cache-key versioning observability. The holdout score
        # cache key carries the metric version (impl + embedding model id),
        # the eval model version, and a schema tag; these fields record what
        # this run actually keyed on, and holdout_live_calls is the count of
        # REAL (uncached) holdout LLM calls — 0 on the stale-replay runs,
        # >0 on any run that measured live.
        "cache_key_schema": HOLDOUT_CACHE_KEY_SCHEMA,
        "cache_key_metric_version": metric_cache_key_version,
        "cache_key_model_version": model_version,
        "fresh_run": fresh,
        # t_d56b1bdf: the GEPA phase (rollouts + reflections) runs with dspy's
        # request cache disabled, so candidate evals are live by construction
        # — a no-op run with live_calls>0 is a MEASURED verdict (baseline
        # still best), not a blind cross-run cache replay. This field
        # explicitly explains the no-op signature at a glance.
        "gepa_cache_disabled": GEPA_CACHE_DISABLED,
        "eval_cache_replay_guard": "gepa_live",
        "baseline_size": len(skill["body"]),
        "evolved_size": len(evolved_body),
        # Full-artifact sizes — the quantity the size_limit gate measures
        # (frontmatter + body). Body-only sizes understated it by the
        # frontmatter (~3.2K on task-orchestrator, t_0106aca8).
        "baseline_full_size": len(skill["raw"]),
        "evolved_full_size": len(evolved_full),
        "train_examples": len(dataset.train),
        "val_examples": len(dataset.val),
        # t_efc5a4be: the acceptance/eval config this run used, the noise-gate
        # decision, the over-cap proposer counters, and the per-candidate
        # acceptance margins (live evidence for the 2-sigma rule).
        "acceptance_config": acceptance_config_dict(),
        "acceptance_gate": acceptance,
        "size_proposer_stats": size_proposer.stats if size_proposer else None,
        "candidate_margins": margin_recorder.candidates if margin_recorder else None,
        "holdout_examples": len(dataset.holdout),
        "elapsed_seconds": elapsed,
        "constraints_passed": all_pass,
        "constraints": [
            {"name": c.constraint_name, "passed": c.passed, "message": c.message}
            for c in evolved_constraints
        ],
        "holdout_complete": not holdout_result["budget_exceeded"],
        "holdout_skipped": holdout_result.get("skipped", False),
        "holdout_examples_evaluated": holdout_result["examples_evaluated"],
        "holdout_examples_total": holdout_result["examples_total"],
        "holdout_cache_hits": holdout_result["cache_hits"],
        "holdout_calls_made": holdout_result["calls_made"],
        "holdout_live_calls": holdout_result["calls_made"],
        "max_budget_seconds": max_budget,
        "gepa_num_threads": num_threads,
        "gepa_time_budget_seconds": gepa_budget,
        "gepa_stopped_early": gepa_stopped_early,
        # t_686b72e6: real LLM token usage + auditable cost (measured tokens
        # x PRICE table; duration formula kept as labeled fallback).
        **build_cost_accounting_metrics(
            usage_tracker, usage_captured, elapsed,
            holdout_result["calls_made"],
        ),
    }
    write_text_guarded(output_dir / "metrics.json", json.dumps(metrics, indent=2), "metrics")

    console.print(f"\n  Output saved to {output_dir}/")

    if improvement > 0:
        console.print(f"\n[bold green]✓ Evolution improved skill by {improvement:+.3f} ({improvement/max(0.001, avg_baseline)*100:+.1f}%)[/bold green]")
        console.print(f"  Review the diff: diff {output_dir}/baseline_skill.md {output_dir}/evolved_skill.md")
    else:
        console.print(f"\n[yellow]⚠ Evolution did not improve skill (change: {improvement:+.3f})[/yellow]")
        console.print("  Try: more iterations, better eval dataset, or different optimizer model")


@click.command()
@click.option("--skill", required=True, help="Name of the skill to evolve")
@click.option("--iterations", default=10, help="Number of GEPA iterations")
@click.option("--eval-source", default="synthetic", type=click.Choice(["synthetic", "golden", "sessiondb"]),
              help="Source for evaluation dataset")
@click.option("--dataset-path", default=None, help="Path to existing eval dataset (JSONL)")
@click.option("--optimizer-model", default="openai/gpt-4.1", help="Model for GEPA reflections")
@click.option("--eval-model", default="openai/gpt-4.1-mini", help="Model for evaluations")
@click.option("--hermes-repo", default=None, help="Path to hermes-agent repo")
@click.option("--run-tests", is_flag=True, help="Run full pytest suite as constraint gate")
@click.option("--dry-run", is_flag=True, help="Validate setup without running optimization")
@click.option("--seed", default=None, type=int, help="Random seed for reproducible dataset splits (default: 42)")
@click.option("--max-budget", default=DEFAULT_MAX_BUDGET_SECONDS, type=int,
              help=f"Hard wall-clock budget in seconds (default {DEFAULT_MAX_BUDGET_SECONDS}; must match the cron gtimeout wrapper)")
@click.option("--holdout-samples", default=3, type=int,
              help="Samples per holdout example, median-aggregated (default 3)")
@click.option("--num-threads", default=DEFAULT_GEPA_NUM_THREADS, type=int,
              help=f"Parallel GEPA rollout evaluation threads (default {DEFAULT_GEPA_NUM_THREADS})")
@click.option("--gepa-time-budget", default=None, type=int,
              help="Wall-clock budget for the GEPA phase in seconds; at expiry the optimizer "
                   "stops gracefully with the best candidate so far "
                   "(default: max_budget - reserve)")
@click.option("--acceptance-sigma-multiple", default=None, type=float,
              help="Noise-aware acceptance threshold as a multiple of the per-example metric sigma. "
                   "Lower lets sub-noise genuine gains clear the deploy gate on a low-variance valset. "
                   f"(default: {ACCEPTANCE_SIGMA_MULTIPLE})")
@click.option("--fresh", is_flag=True,
              help="Force live measurement (t_e3ae2041): ignore the holdout score cache and "
                   "disable dspy's request cache, so every LLM call is live. For verification "
                   "runs that must not replay stale scores. Equivalent: EVOLVE_FRESH=1. "
                   "The versioned holdout score cache is still written afterward.")
def main(skill, iterations, eval_source, dataset_path, optimizer_model, eval_model, hermes_repo, run_tests, dry_run, seed, max_budget, holdout_samples, num_threads, gepa_time_budget, acceptance_sigma_multiple, fresh):
    """Evolve a Hermes Agent skill using DSPy + GEPA optimization."""
    evolve(
        skill_name=skill,
        iterations=iterations,
        eval_source=eval_source,
        dataset_path=dataset_path,
        optimizer_model=optimizer_model,
        eval_model=eval_model,
        hermes_repo=hermes_repo,
        run_tests=run_tests,
        dry_run=dry_run,
        seed=seed,
        max_budget=max_budget,
        holdout_samples=holdout_samples,
        num_threads=num_threads,
        gepa_time_budget=gepa_time_budget,
        acceptance_sigma_multiple=acceptance_sigma_multiple,
        fresh=fresh,
    )


if __name__ == "__main__":
    main()
