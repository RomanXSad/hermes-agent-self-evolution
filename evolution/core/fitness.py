"""Fitness functions for evaluating evolved artifacts.

Uses LLM-as-judge with rubrics to score agent outputs.
Supports length penalties and multi-dimensional scoring.

The main scoring metric (skill_fitness_metric) uses embedding similarity
(sentence-transformers). The keyword-overlap fallback was REMOVED
(t_abfbebb2): scoring silently degraded to a verbosity-rewarding proxy on
every run since 2026-08-04 because the eval python lacked
sentence-transformers, so GEPA optimized the fallback while the code
"intended" embeddings — with no observability and no record of which
metric actually ran. A missing embedding scorer now RAISES: a run must
never silently optimize a different metric than the one recorded in
metrics.json.
"""

import os

# torch's bundled libomp collides with a second libomp already loaded in the
# Homebrew eval python (OMP Error #15 "already initialized" -> Abort trap 6
# at `import torch`). KMP_DUPLICATE_LIB_OK=TRUE is the documented workaround;
# without it the embedding scorer hard-crashes the whole evolution process
# (t_abfbebb2). Set BEFORE any sentence_transformers/torch import, and also
# exported in cron-evolve.sh for processes that never import this module.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import re
from dataclasses import dataclass
from typing import Optional

import dspy
from rich.console import Console

from evolution.core.config import EvolutionConfig


console = Console()

# ── Embedding-based scorer ──────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_EMBEDDING_SCORER = None  # Lazy singleton


class FitnessMetricError(RuntimeError):
    """Raised when the embedding scorer required by skill_fitness_metric is
    unavailable. Deliberately fatal (t_abfbebb2): there is no fallback."""


def _get_embedding_scorer():
    """Return the EmbeddingScorer singleton (lazy init).

    Returns None only when sentence-transformers is not installed. Any other
    failure (model download, load, encode) propagates — a broken scorer must
    be loud, not silently absent.
    """
    global _EMBEDDING_SCORER
    if _EMBEDDING_SCORER is not None:
        return _EMBEDDING_SCORER
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
        model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
        _EMBEDDING_SCORER = {"model": model, "np": np}
        return _EMBEDDING_SCORER
    except ImportError:
        return None


def _require_embedding_scorer():
    """Return the embedding scorer or raise FitnessMetricError (no fallback)."""
    scorer = _get_embedding_scorer()
    if scorer is None:
        raise FitnessMetricError(
            "skill_fitness_metric requires sentence-transformers "
            f"(model {EMBEDDING_MODEL_NAME}) but it is not installed in "
            f"{os.path.dirname(sys.executable)}. The keyword-overlap "
            "fallback was REMOVED (t_abfbebb2) — it silently rewarded "
            "verbosity on every run. Install it: "
            "`python -m pip install sentence-transformers` "
            "(into HERMES_PYTHON)."
        )
    return scorer


def embedding_scorer_available() -> bool:
    """True when the sentence-transformers embedding scorer can be loaded."""
    return _get_embedding_scorer() is not None


def current_metric_id() -> str:
    """Identity of the metric actually in effect, for metrics.json and cache keys.

    Since the keyword-overlap fallback is fatal (t_abfbebb2), the embedding
    metric is the only possible outcome; a missing scorer raises instead of
    reporting a metric that did not run.
    """
    _require_embedding_scorer()
    return EMBEDDING_MODEL_NAME


# Metric IMPLEMENTATION version (t_e3ae2041). Bump whenever
# skill_fitness_metric's scoring SEMANTICS change in a way that makes scores
# incomparable with earlier runs — blend weights, penalty formulas, scoring
# branches. The embedding model id (current_metric_id) is the metric's MODEL;
# this constant is the metric's IMPLEMENTATION version. Both ride in the
# holdout cache key, so either a semantic change or an embedding-model change
# invalidates every stale cached score.
METRIC_IMPL_VERSION = "1"


def metric_cache_component() -> str:
    """Metric identity for holdout cache keys: impl version + embedding model id.

    e.g. ``1:sentence-transformers/all-MiniLM-L6-v2``. Carried in the
    holdout cache key (t_e3ae2041) so scores computed by one metric
    definition are never replayed under another. The keyword-overlap
    fallback is fatal (t_abfbebb2), so this always names the embedding
    metric when it returns.
    """
    return f"{METRIC_IMPL_VERSION}:{current_metric_id()}"


def _embedding_similarity(expected: str, actual: str) -> float:
    """Compute cosine similarity between expected and actual embeddings.

    Returns 0.0-1.0 float; 0.0 for empty strings (no basis for similarity —
    the metric's length-aware base still applies). Raises
    FitnessMetricError when the scorer is unavailable (no fallback).
    """
    scorer = _require_embedding_scorer()
    if not expected.strip() or not actual.strip():
        return 0.0
    model = scorer["model"]
    np = scorer["np"]
    emb = model.encode([expected, actual], normalize_embeddings=True)
    cos_sim = float(np.dot(emb[0], emb[1]))
    return max(0.0, min(1.0, cos_sim))


@dataclass
class FitnessScore:
    """Multi-dimensional fitness score."""
    correctness: float = 0.0  # Did the agent produce correct output? (0-1)
    procedure_following: float = 0.0  # Did it follow the skill's procedure? (0-1)
    conciseness: float = 0.0  # Was it appropriately concise? (0-1)
    length_penalty: float = 0.0  # Penalty for being too verbose (0-1, 0 = no penalty)
    feedback: str = ""  # Textual feedback for GEPA's reflective analysis

    @property
    def composite(self) -> float:
        """Weighted composite score."""
        raw = (
            0.5 * self.correctness
            + 0.3 * self.procedure_following
            + 0.2 * self.conciseness
        )
        return max(0.0, raw - self.length_penalty)


class LLMJudge:
    """LLM-as-judge scorer with rubric-based evaluation.

    Scores agent outputs on multiple dimensions and provides
    textual feedback that GEPA can use for reflective mutation.
    """

    class JudgeSignature(dspy.Signature):
        """Evaluate an agent's response against an expected behavior rubric.

        Score the response on three dimensions (0.0 to 1.0 each):
        1. correctness: Did the response correctly address the task?
        2. procedure_following: Did it follow the expected approach/procedure?
        3. conciseness: Was it appropriately concise without omitting important info?

        Also provide specific, actionable feedback on what could be improved.
        """
        task_input: str = dspy.InputField(desc="The task the agent was given")
        expected_behavior: str = dspy.InputField(desc="Rubric describing what a good response looks like")
        agent_output: str = dspy.InputField(desc="The agent's actual response")
        skill_text: str = dspy.InputField(desc="The skill/instructions the agent was following")
        correctness: float = dspy.OutputField(desc="Score 0.0-1.0: Did the response correctly address the task?")
        procedure_following: float = dspy.OutputField(desc="Score 0.0-1.0: Did it follow the expected procedure?")
        conciseness: float = dspy.OutputField(desc="Score 0.0-1.0: Appropriately concise?")
        feedback: str = dspy.OutputField(desc="Specific, actionable feedback on what could be improved")

    def __init__(self, config: EvolutionConfig):
        self.config = config
        self.judge = dspy.ChainOfThought(self.JudgeSignature)

    def score(
        self,
        task_input: str,
        expected_behavior: str,
        agent_output: str,
        skill_text: str,
        artifact_size: Optional[int] = None,
        max_size: Optional[int] = None,
    ) -> FitnessScore:
        """Score an agent output using LLM-as-judge."""

        lm = dspy.LM(self.config.eval_model)

        with dspy.context(lm=lm):
            result = self.judge(
                task_input=task_input,
                expected_behavior=expected_behavior,
                agent_output=agent_output,
                skill_text=skill_text,
            )

        # Parse scores (clamp to 0-1)
        correctness = _parse_score(result.correctness)
        procedure_following = _parse_score(result.procedure_following)
        conciseness = _parse_score(result.conciseness)

        # Length penalty
        length_penalty = 0.0
        if artifact_size is not None and max_size is not None:
            ratio = artifact_size / max_size
            if ratio > 0.9:
                # Penalty ramps from 0 at 90% to 0.3 at 100%+
                length_penalty = min(0.3, (ratio - 0.9) * 3.0)

        return FitnessScore(
            correctness=correctness,
            procedure_following=procedure_following,
            conciseness=conciseness,
            length_penalty=length_penalty,
            feedback=str(result.feedback),
        )


def _verbosity_penalty(agent_output: str, expected: str) -> float:
    """Cost for outputs much longer than the expected behavior (P2, t_58d11de6).

    Root cause (web-research 2026-08-04): both scoring branches reward
    verbosity — keyword overlap rises as a longer output recites more
    expected keywords, and the embedding branch adds a length bonus up to
    2x the expected length — so GEPA grew the skill body (+56.5%) to make
    outputs longer and score higher, with no cost for the bloat.

    Normalized (t_efc5a4be, change 5): the old ramp ``min(0.3, (ratio-1)*1.5)``
    saturated at the 0.3 cap for every ratio >= 1.2, so in practice ALL
    outputs (274/274 baseline + 15/15 candidate on pipeline-verification
    20260807_120902) paid an identical 0.300 — a constant offset that
    differentiated nothing, compressed the score range, and floored weak
    examples to 0 (``max(0.0, base - 0.3)``), shrinking the effective
    acceptance minibatch below its nominal size. The penalty is now a
    smooth function of the output-length ratio, ``0.3 * (1 - 1/ratio)``:
    free at/under expected length, gently rising through the operating
    range (1.2x -> 0.05, 1.5x -> 0.10, 2x -> 0.15) and asymptotic to the
    same 0.3 ceiling for extreme bloat (4x -> 0.225). Anti-verbosity
    pressure is preserved (monotone increasing) without the constant-offset
    floor effect. Returns 0 for degenerate inputs.
    """
    expected_len = len(expected.strip())
    if expected_len <= 0:
        return 0.0
    ratio = len(agent_output.strip()) / expected_len
    if ratio <= 1.0:
        return 0.0
    return 0.3 * (1.0 - 1.0 / ratio)


def skill_fitness_metric(example: dspy.Example, prediction: dspy.Prediction, trace=None) -> float:
    """DSPy-compatible metric function for skill optimization.

    This is what gets passed to dspy.GEPA(metric=...).
    Returns a float 0-1 score.

    Scores embedding similarity (sentence-transformers) against the expected
    behavior, minus a verbosity cost (see _verbosity_penalty) so
    longer-than-expected outputs are never rewarded. Raises
    FitnessMetricError if the embedding scorer is unavailable — the metric
    must never silently degrade to a different (verbosity-rewarding)
    definition (t_abfbebb2).
    """
    # The prediction should have an 'output' field with the agent's response
    agent_output = getattr(prediction, "output", "") or ""
    expected = getattr(example, "expected_behavior", "") or ""

    if not agent_output.strip():
        return 0.0

    # Fatal when embeddings are unavailable — no keyword-overlap fallback.
    _require_embedding_scorer()

    verbosity_penalty = _verbosity_penalty(agent_output, expected)

    # Embedding similarity is the ONLY scoring branch. A similarity of
    # exactly 0.0 (orthogonal embeddings or empty strings) is a legitimate
    # embedding-branch result, NOT a signal to switch metric — the old
    # `if emb_score > 0.0` gate silently routed zero-similarity examples
    # into the fallback too.
    emb_score = _embedding_similarity(expected, agent_output)
    # Blend: 70% embedding similarity + 30% length-aware base
    # The base component rewards non-empty, non-trivial output
    length_ratio = min(1.0, len(agent_output.strip()) / max(1, len(expected.strip()) * 2))
    base = 0.7 * emb_score + 0.3 * (0.3 + 0.7 * length_ratio)
    return max(0.0, min(1.0, base - verbosity_penalty))


def _parse_score(value) -> float:
    """Parse a score value, handling various LLM output formats."""
    if isinstance(value, (int, float)):
        return min(1.0, max(0.0, float(value)))
    try:
        return min(1.0, max(0.0, float(str(value).strip())))
    except (ValueError, TypeError):
        return 0.5  # Default to neutral on parse failure


# ── LLM-judge PAIR metric (H4, t_5d182d20) ──────────────────────────────
# H3 verdict (t_45ccd1cf): the embedding similarity metric
# (all-MiniLM-L6-v2) lacks resolution for task-orchestrator edits —
# identical programs drift -0.0133 within a run and +0.017..+0.029 across
# runs, so the paired 2-sigma gate cannot separate a known-good edit from
# noise. The H4 replacement is a coarse LLM-judge PAIR verdict per holdout
# example: does the candidate output beat the baseline output on the SAME
# task? Aggregated per-example verdicts (+1/0/-1) become the deltas fed to
# the existing noise_aware_acceptance gate. Judge calls are single-pass
# completions; presentation order is randomized per example (candidate
# first on even indices) to cancel position bias (H3 measured -0.0133
# order drift). This metric deliberately does NOT need sentence-transformers.
JUDGE_METRIC_IMPL_VERSION = "1"
JUDGE_MODEL_NAME = "deepseek/deepseek-chat"
JUDGE_MAX_OUTPUT_CHARS = 2500


def judge_metric_id() -> str:
    """Identity of the judge pair metric for reports / cache keys."""
    return f"judge-pair-v{JUDGE_METRIC_IMPL_VERSION}:{JUDGE_MODEL_NAME}"


def _judge_truncate(text: str, max_chars: int) -> str:
    text = text or ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n…[truncated {len(text) - max_chars} chars]"


def _build_judge_prompt(example, baseline_output: str, candidate_output: str,
                        candidate_first: bool, anti_bias: bool = False) -> str:
    """One-pass pair-judgment prompt.

    ``candidate_first=True`` presents the candidate as OUTPUT A and the
    baseline as OUTPUT B; False swaps them. The verdict is always encoded
    candidate-relative, so presentation order cancels at the aggregate.
    ``anti_bias=True`` (H5, t_5030427b) appends an explicit instruction to
    judge content only and ignore presentation order — the AB variant
    tested against this base prompt.
    """
    task_input = _judge_truncate(getattr(example, "task_input", "") or "", 1500)
    expected = _judge_truncate(getattr(example, "expected_behavior", "") or "", 1500)
    base = _judge_truncate(baseline_output, JUDGE_MAX_OUTPUT_CHARS)
    cand = _judge_truncate(candidate_output, JUDGE_MAX_OUTPUT_CHARS)
    a, b = (cand, base) if candidate_first else (base, cand)
    prompt = (
        "You are an impartial judge comparing two responses to the same task.\n\n"
        f"TASK:\n{task_input}\n\n"
        f"EXPECTED BEHAVIOR (rubric):\n{expected}\n\n"
        f"OUTPUT A:\n{a}\n\n"
        f"OUTPUT B:\n{b}\n\n"
        "Which output better fulfills the task and expected behavior?\n"
        "Reply with exactly one token: A, B, or TIE."
    )
    if anti_bias:
        prompt += (
            "\n\nIMPORTANT: OUTPUT A and OUTPUT B are presented in RANDOM "
            "order; their positions carry no information. Judge the CONTENT "
            "of each output against the task and expected behavior ONLY. "
            "Never prefer an output because of its position (A or B)."
        )
    return prompt


def _parse_pair_verdict(text, candidate_first: bool) -> float:
    """Map a judge response to a candidate-relative verdict.

    +1.0 candidate wins, -1.0 candidate loses, 0.0 tie/unparseable.
    ``candidate_first`` tells us whether the candidate was presented as A.
    A lowercase article 'a' must NOT count as a vote for Output A, so only
    a standalone UPPERCASE letter is accepted.
    """
    t = (text or "").strip()
    if not t:
        return 0.0
    upper = t.upper()
    if "TIE" in upper:
        return 0.0
    m = re.search(r"\b[A-B]\b", t)
    if not m:
        return 0.0
    letter = m.group(0)
    candidate_won = (letter == "A") == candidate_first
    return 1.0 if candidate_won else -1.0


def _judge_pair_call(example, baseline_output: str, candidate_output: str, *,
                     lm, candidate_first: bool, anti_bias: bool = False) -> float:
    """One raw judge call for a (baseline, candidate) output pair.

    Shared by judge_pair_metric (H4) and judge_consensus_metric (H5):
    build the prompt for the requested presentation order, call the LM,
    parse the single-token verdict into +1/0/-1 candidate-relative.
    """
    prompt = _build_judge_prompt(example, baseline_output, candidate_output,
                                 candidate_first, anti_bias=anti_bias)
    out = lm(prompt)
    text = out[0] if isinstance(out, (list, tuple)) and out else out
    if isinstance(text, dict):
        text = text.get("text", "")
    return _parse_pair_verdict(str(text), candidate_first)


def judge_pair_metric(example, baseline_prediction, candidate_prediction, *,
                      lm=None, candidate_first: bool = False) -> float:
    """LLM-judge PAIR verdict for one holdout example (H4, t_5d182d20).

    The pair analogue of skill_fitness_metric for the metric slot: where
    skill_fitness_metric scores ONE output against the rubric, this scores
    the CANDIDATE output against the BASELINE output on the same example
    and returns a coarse ordinal verdict (+1 candidate better / 0 tie /
    -1 candidate worse). Aggregated per-example verdicts feed the same
    noise_aware_acceptance gate (deltas = verdict - 0).

    ``lm`` is a dspy.LM (typically JitteredRetryLM from make_lm with
    cache=False for live runs). When None, a default LM is built from
    EvolutionConfig().eval_model.
    """
    baseline_output = getattr(baseline_prediction, "output", "") or ""
    candidate_output = getattr(candidate_prediction, "output", "") or ""
    if not candidate_output.strip():
        return -1.0  # an empty candidate output is a clear loss
    if not baseline_output.strip():
        return 1.0
    if lm is None:
        lm = dspy.LM(EvolutionConfig().eval_model)
    return _judge_pair_call(example, baseline_output, candidate_output,
                            lm=lm, candidate_first=candidate_first)


# ── LLM-judge CONSENSUS pair metric (H5, t_5030427b) ────────────────────
# H4 verdict (t_5d182d20): the single-call judge pair metric is dominated
# by PRIMACY bias — 4/6 raw judgments flip with presentation order, ~73%
# first-position pick, per-order means swing ±0.47, per-example agreement
# with truth only ~57% (sign-test p≈0.29) → known-good +0.133 < the 2-sigma
# floor 0.368 at n=30, n≈226 required at the current signal. H5 removes the
# position component STRUCTURALLY, per example: judge BOTH presentation
# orders (candidate-first AND baseline-first); verdict = +1 only when both
# calls prefer the candidate, -1 only when both prefer the baseline, 0
# (tie) on any disagreement. Expected per-example agreement ~p²/(p²+(1-p)²)
# ≈ 0.64 at H4's p≈0.57, and the null (identical outputs) collapses toward
# ties because the position bias produces OPPOSITE verdicts in the two
# orders.
JUDGE_CONSENSUS_IMPL_VERSION = "1"

# Experimental raw-pair capture for the H5 driver: judge_consensus_metric
# appends (candidate_first_verdict, baseline_first_verdict) per example;
# the driver resets before each phase and derives flip/tie statistics from
# it. Appends are atomic under the GIL (safe with the holdout thread pool).
# Not part of the metric contract — removable after H5.
_JUDGE_CONSENSUS_RAW: list = []


def reset_judge_consensus_raw() -> None:
    """Clear the raw (cand-first, base-first) verdict capture list."""
    _JUDGE_CONSENSUS_RAW.clear()


def judge_consensus_metric_id() -> str:
    """Identity of the consensus pair metric for reports."""
    return f"judge-consensus-v{JUDGE_CONSENSUS_IMPL_VERSION}:{JUDGE_MODEL_NAME}"


def judge_consensus_metric(example, baseline_prediction, candidate_prediction, *,
                           lm=None, candidate_first: bool = False,
                           anti_bias: bool = False) -> float:
    """H5 consensus pair verdict: judge BOTH presentation orders.

    Drop-in for the evaluate_holdout ``pair_metric`` slot (``candidate_first``
    is accepted for signature compatibility but IGNORED — both orders are
    always run). Verdict: +1 only if both calls prefer the candidate, -1
    only if both prefer the baseline, 0 on any disagreement (the position
    component cancels per-example: a primacy-biased judge picks the
    candidate in one order and the baseline in the other → tie).

    ``anti_bias=True`` uses the H5 anti-bias prompt variant (explicit
    "judge content only, ignore presentation order" instruction) — the
    AB test vs the H4 base prompt.
    """
    baseline_output = getattr(baseline_prediction, "output", "") or ""
    candidate_output = getattr(candidate_prediction, "output", "") or ""
    if not candidate_output.strip():
        return -1.0  # an empty candidate output is a clear loss
    if not baseline_output.strip():
        return 1.0
    if lm is None:
        lm = dspy.LM(EvolutionConfig().eval_model)
    v_cf = _judge_pair_call(example, baseline_output, candidate_output, lm=lm,
                            candidate_first=True, anti_bias=anti_bias)
    v_bf = _judge_pair_call(example, baseline_output, candidate_output, lm=lm,
                            candidate_first=False, anti_bias=anti_bias)
    _JUDGE_CONSENSUS_RAW.append((v_cf, v_bf))
    if v_cf > 0 and v_bf > 0:
        return 1.0
    if v_cf < 0 and v_bf < 0:
        return -1.0
    return 0.0
