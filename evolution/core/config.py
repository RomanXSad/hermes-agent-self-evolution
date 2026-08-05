"""Configuration and hermes-agent repo discovery."""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EvolutionConfig:
    """Configuration for a self-evolution optimization run."""

    # hermes-agent repo path
    hermes_agent_path: Path = field(default_factory=lambda: get_hermes_agent_path())

    # Optimization parameters
    iterations: int = 10
    population_size: int = 5

    # LLM configuration
    optimizer_model: str = "openai/gpt-4.1"  # Model for GEPA reflections
    eval_model: str = "openai/gpt-4.1-mini"  # Model for LLM-as-judge scoring
    judge_model: str = "openai/gpt-4.1"  # Model for dataset generation

    # Constraints
    max_skill_size: int = 20_000  # 20KB default (was 15KB — NLAH frontmatter adds size)
    max_tool_desc_size: int = 500  # chars
    max_param_desc_size: int = 200  # chars
    max_prompt_growth: float = 0.5  # 50% max growth over baseline (was 0.2)
    # Hard absolute growth cap — never exceeded, even with a waiver. Prevents
    # unbounded bloat: an artifact may only grow past max_prompt_growth when a
    # material valset improvement (growth_waiver_min_improvement) justifies it.
    max_prompt_growth_hard: float = 1.0  # 100% max growth, absolute ceiling
    # Minimum absolute score delta (on the 0-1 metric scale) an evolved
    # artifact must beat the baseline by to earn a growth waiver.
    growth_waiver_min_improvement: float = 0.03

    # Compactness pressure on the GEPA objective (esc-20260803-041142-7c0d).
    # GEPA's metric score is reduced by ``compactness_weight * growth`` when
    # a candidate's body grows past ``max_prompt_growth`` (soft cap) relative
    # to the baseline body (see compactness_penalty in evolve_skill.py for
    # the exact formula). This steers the optimizer away from bloated
    # variants that the growth_limit gate would reject anyway (gmail-monitor:
    # +259.3% body growth tripped the +100% hard cap twice).
    # 0 disables the penalty entirely (pre-fix behavior).
    # Basis (t_58d11de6, web-research 2026-08-04 root cause): the earlier
    # EXCESS-based formula (weight * (growth - soft_cap)) was structurally
    # too weak in the +50-100% band — at C3's 0.06 a +56.5% candidate lost
    # 0.0039 (at 0.15: 0.0097), both below the +0.011 raw score the added
    # content bought, so GEPA selected the bloated candidate the gate then
    # rejected. The total-growth basis at 0.15 (t_58d11de6) made +56.5%
    # cost 0.085, but the Aug 6 recurrence (t_25acb352) proved that is
    # STILL ~6.5x below GEPA's internal raw gain: GEPA compares per-example
    # SUMS (acceptance minibatches) and AVERAGES (valset Pareto), so a
    # per-candidate penalty divided by n_val=23 lands at 0.0037/example
    # while the bloated candidate's measured raw gain was +0.024/example
    # (summed +0.54 over the valset). The weight is therefore raised to 0.6
    # AND the penalty ramps superlinearly past the soft cap
    # (× (1 + compactness_ramp * excess)), so +55.9% now costs 0.73 total
    # (0.032/example — above the +0.024 observed gain) and the +50-60%
    # failure band is rejected internally while sub-cap growth stays free.
    # gmail-monitor +259.3% now hits the 1.0 cap (was 0.389); the growth
    # gate remains the final arbiter.
    compactness_weight: float = 0.6
    # Superlinear steepening past the soft cap: penalty multiplies by
    # (1 + compactness_ramp * (growth - max_prompt_growth)) once the cap is
    # crossed, so the marginal cost of bloat rises with the excess instead of
    # staying flat (t_25acb352). 0 keeps the plain total-growth basis.
    compactness_ramp: float = 20.0

    # Section-coverage anchor penalty on the GEPA objective (design C2,
    # t_ad534cdc). Fallback structural-drift guard: each baseline markdown
    # section header missing from the candidate body costs
    # ``section_anchor_weight`` in the GEPA metric, capped at
    # ``section_anchor_max_penalty``. The semantic metric only sees OUTPUT
    # similarity, so without this a candidate can silently drop a section
    # (gmail-monitor's send-email) and still score well when the valset lacks
    # examples exercising it — the zero-diff baseline replay failure mode
    # (t_d4123480). 0 disables the guard entirely.
    section_anchor_weight: float = 0.05
    section_anchor_max_penalty: float = 0.25

    # Random seed for reproducibility
    random_seed: int = 42

    # Eval dataset
    eval_dataset_size: int = 60  # Base examples for small skills; auto-scaled up
    base_eval_dataset_size: int = 60  # Minimum examples before scaling by skill size
    dataset_size_per_10k_chars: int = 10  # Extra examples per 10K chars beyond first 5K
    max_eval_dataset_size: int = 150  # Cap on total scaled dataset size
    eval_temperature: float = 0.0  # 0 = deterministic generation for stable scoring
    train_ratio: float = 0.5
    val_ratio: float = 0.25
    holdout_ratio: float = 0.25

    # Benchmark gating
    run_pytest: bool = True
    run_tblite: bool = False  # Expensive — opt-in
    tblite_regression_threshold: float = 0.02  # Max 2% regression allowed

    # Output
    output_dir: Path = field(default_factory=lambda: Path("./output"))
    create_pr: bool = True


def get_hermes_agent_path() -> Path:
    """Discover the hermes-agent repo path.

    Priority:
    1. HERMES_AGENT_REPO env var
    2. ~/.hermes/hermes-agent (standard install location)
    3. ../hermes-agent (sibling directory)
    """
    env_path = os.getenv("HERMES_AGENT_REPO")
    if env_path:
        p = Path(env_path).expanduser()
        if p.exists():
            return p

    home_path = Path.home() / ".hermes" / "hermes-agent"
    if home_path.exists():
        return home_path

    sibling_path = Path(__file__).parent.parent.parent / "hermes-agent"
    if sibling_path.exists():
        return sibling_path

    raise FileNotFoundError(
        "Cannot find hermes-agent repo. Set HERMES_AGENT_REPO env var "
        "or ensure it exists at ~/.hermes/hermes-agent"
    )
