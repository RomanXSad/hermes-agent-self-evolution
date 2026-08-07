"""Fitness functions for evaluating evolved artifacts.

Uses LLM-as-judge with rubrics to score agent outputs.
Supports length penalties and multi-dimensional scoring.

The main scoring metric (skill_fitness_metric) uses embedding similarity
(sentence-transformers) when available, with keyword-overlap fallback.
"""

import dspy
from dataclasses import dataclass
from typing import Optional

from rich.console import Console

from evolution.core.config import EvolutionConfig


console = Console()

# ── Optional embedding-based scorer ──────────────────────────────────────
_EMBEDDING_SCORER = None  # Lazy singleton
_EMBEDDING_FALLBACK_WARNED = False  # Warn once per process, then stay quiet


def _warn_embedding_fallback() -> None:
    """Emit a one-time prominent warning when the embedding scorer is absent.

    Root cause (t_58d11de6, web-research 2026-08-04): the metric's embedding
    branch silently fell back to keyword overlap on every run because the
    eval python has no torch/sentence-transformers — so GEPA optimized a
    verbosity-rewarding metric while the code "intended" embeddings, with no
    observability. A run must never silently optimize the fallback again.
    """
    global _EMBEDDING_FALLBACK_WARNED
    if _EMBEDDING_FALLBACK_WARNED:
        return
    _EMBEDDING_FALLBACK_WARNED = True
    console.print(
        "[yellow]⚠ sentence-transformers unavailable — skill_fitness_metric is "
        "using the KEYWORD-OVERLAP fallback (verbosity-rewarding), not the "
        "intended embedding metric. Install torch + sentence-transformers "
        "into the eval python (HERMES_PYTHON) or accept fallback scoring "
        "(web-research root cause 2026-08-04).[/yellow]"
    )


def embedding_scorer_available() -> bool:
    """True when the sentence-transformers embedding scorer can be loaded."""
    return _get_embedding_scorer() is not None


def _get_embedding_scorer():
    """Return the EmbeddingScorer singleton (lazy init).

    Returns None if sentence-transformers is not installed.
    """
    global _EMBEDDING_SCORER
    if _EMBEDDING_SCORER is not None:
        return _EMBEDDING_SCORER
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
        model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        _EMBEDDING_SCORER = {"model": model, "np": np}
        return _EMBEDDING_SCORER
    except ImportError:
        return None


def _embedding_similarity(expected: str, actual: str) -> float:
    """Compute cosine similarity between expected and actual embeddings.

    Returns 0.0-1.0 float.  Returns 0.0 if sentence-transformers is
    unavailable or either string is empty.
    """
    scorer = _get_embedding_scorer()
    if scorer is None:
        return 0.0  # Caller must fall back
    if not expected.strip() or not actual.strip():
        return 0.0
    model = scorer["model"]
    np = scorer["np"]
    emb = model.encode([expected, actual], normalize_embeddings=True)
    cos_sim = float(np.dot(emb[0], emb[1]))
    return max(0.0, min(1.0, cos_sim))


def _keyword_overlap(expected: str, actual: str) -> float:
    """Simple keyword overlap score — fast proxy when embeddings unavailable."""
    expected_lower = expected.lower()
    actual_lower = actual.lower()
    expected_words = set(expected_lower.split())
    actual_words = set(actual_lower.split())
    if not expected_words:
        return 0.5
    overlap = len(expected_words & actual_words) / len(expected_words)
    return 0.3 + (0.7 * overlap)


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

    Uses embedding similarity (sentence-transformers) when available,
    falling back to keyword overlap for speed. Both branches subtract a
    verbosity cost (see _verbosity_penalty) so longer-than-expected outputs
    are never rewarded (web-research root cause 2026-08-04).
    """
    # The prediction should have an 'output' field with the agent's response
    agent_output = getattr(prediction, "output", "") or ""
    expected = getattr(example, "expected_behavior", "") or ""
    task = getattr(example, "task_input", "") or ""

    if not agent_output.strip():
        return 0.0

    verbosity_penalty = _verbosity_penalty(agent_output, expected)

    # Try embedding similarity first — captures semantic quality
    emb_score = _embedding_similarity(expected, agent_output)
    if emb_score > 0.0:
        # Blend: 70% embedding similarity + 30% length-aware base
        # The base component rewards non-empty, non-trivial output
        length_ratio = min(1.0, len(agent_output.strip()) / max(1, len(expected.strip()) * 2))
        base = 0.7 * emb_score + 0.3 * (0.3 + 0.7 * length_ratio)
        return max(0.0, min(1.0, base - verbosity_penalty))

    # Fallback: quick keyword overlap (for speed during optimization)
    if _get_embedding_scorer() is None:
        _warn_embedding_fallback()
    overlap = _keyword_overlap(expected, agent_output)
    return max(0.0, min(1.0, overlap - verbosity_penalty))


def _parse_score(value) -> float:
    """Parse a score value, handling various LLM output formats."""
    if isinstance(value, (int, float)):
        return min(1.0, max(0.0, float(value)))
    try:
        return min(1.0, max(0.0, float(str(value).strip())))
    except (ValueError, TypeError):
        return 0.5  # Default to neutral on parse failure
