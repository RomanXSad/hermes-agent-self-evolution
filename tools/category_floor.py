#!/usr/bin/env python3
"""A4 category-floor utility for the merged web-research skill (t_33da7451).

Scores the merged SKILL.md against the baseline on the train+val+holdout
union, grouped by the 11 A4 categories, and exits 1 if any category's mean
score delta (merged - baseline) drops below the floor (-0.05).

Uses the same scoring path as the evolution pipeline (SkillModule +
evaluate_holdout + skill_fitness_metric) but with ``cache_key=None`` so every
score is computed fresh — immune to the stale holdout_scores.json bug (D6).

Usage (standalone, no 480s watchdog — cold dspy cache expected, ~10-20 min):

    HERMES_PYTHON tools/category_floor.py \\
        --baseline output/web-research/20260801_040332/baseline_skill.md \\
        --merged /Users/valera/workspace/skills/research/web-research/SKILL.md \\
        [--dataset-dir datasets/skills/web-research] \\
        [--model deepseek/deepseek-chat] [--samples 3] [--floor -0.05]
"""

import argparse
import sys
from pathlib import Path

import dspy

from evolution.core.dataset_builder import EvalDataset
from evolution.core.fitness import skill_fitness_metric
from evolution.skills.evolve_skill import evaluate_holdout, make_lm
from evolution.skills.skill_module import SkillModule, load_skill

A4_CATEGORIES = [
    "never_fabricate",
    "concatenated_hrefs",
    "complete_blockout",
    "captcha_handling",
    "engine_failure_recovery",
    "lead_generation_research",
    "alibaba_js_rendering",
    "good_finance_sources",
    "financial_data_freshness",
    "china_sourcing",
    "tool_availability_session",
]


def _mean(values) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="A4 category-floor check: merged vs baseline per-category score deltas."
    )
    parser.add_argument("--baseline", required=True, type=Path,
                        help="baseline SKILL.md path (e.g. output/web-research/<run>/baseline_skill.md)")
    parser.add_argument("--merged", required=True, type=Path,
                        help="merged SKILL.md path (the deployed skill file)")
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/skills/web-research"),
                        help="dir containing train/val/holdout.jsonl (default: datasets/skills/web-research)")
    parser.add_argument("--model", default="deepseek/deepseek-chat",
                        help="eval model (default: deepseek/deepseek-chat)")
    parser.add_argument("--samples", type=int, default=3,
                        help="samples per example (default: 3, matches pipeline)")
    parser.add_argument("--floor", type=float, default=-0.05,
                        help="per-category floor on mean delta (default: -0.05, A4)")
    args = parser.parse_args()

    if not args.baseline.exists():
        parser.error(f"--baseline not found: {args.baseline}")
    if not args.merged.exists():
        parser.error(f"--merged not found: {args.merged}")
    if not args.dataset_dir.exists():
        parser.error(f"--dataset-dir not found: {args.dataset_dir}")

    dataset = EvalDataset.load(args.dataset_dir)
    union = dataset.train + dataset.val + dataset.holdout
    print(f"Loaded {len(union)} examples from {args.dataset_dir} "
          f"(train {len(dataset.train)} / val {len(dataset.val)} / holdout {len(dataset.holdout)})")

    baseline_body = load_skill(args.baseline)["body"]
    merged_body = load_skill(args.merged)["body"]
    baseline_module = SkillModule(baseline_body)
    merged_module = SkillModule(merged_body)

    lm = make_lm(args.model)
    dspy.configure(lm=lm)

    # Group union examples by category.
    by_category: dict[str, list] = {}
    for ex in union:
        by_category.setdefault(ex.category, []).append(ex)

    rows = []
    failures = []
    for cat in A4_CATEGORIES:
        examples = by_category.get(cat, [])
        if not examples:
            print(f"  {cat:<28} no examples in union — not evaluated")
            continue
        dspy_examples = [
            dspy.Example(task_input=ex.task_input, expected_behavior=ex.expected_behavior)
            .with_inputs("task_input")
            for ex in examples
        ]
        # cache_key=None => fresh scores every run (D6: no stale holdout cache)
        result = evaluate_holdout(
            dspy_examples,
            baseline_module,
            merged_module,
            lm=lm,
            samples=args.samples,
            metric=skill_fitness_metric,
            max_budget_seconds=None,
            cache_key=None,
        )
        baseline_scores = result["baseline_scores"]
        merged_scores = result["evolved_scores"]
        n = len(baseline_scores)
        mean_b = _mean(baseline_scores)
        mean_m = _mean(merged_scores)
        delta = mean_m - mean_b
        ok = delta >= args.floor
        rows.append((cat, n, mean_b, mean_m, delta, ok))
        if not ok:
            failures.append((cat, delta))
        flag = "PASS" if ok else "FAIL"
        print(f"  {cat:<28} n={n:<3} baseline={mean_b:.4f} merged={mean_m:.4f} "
              f"delta={delta:+.4f}  [{flag}]")

    print("\nSummary (A4 floor = {:.3f}):".format(args.floor))
    for cat, n, mean_b, mean_m, delta, ok in rows:
        print(f"  {cat:<28} {delta:+.4f} {'PASS' if ok else 'FAIL'}")
    if not rows:
        print("  no A4 categories evaluated — check dataset categories")
        return 1

    if failures:
        print("\nA4 FAIL — categories below floor:")
        for cat, delta in failures:
            print(f"  {cat}: {delta:+.4f} < {args.floor}")
        return 1

    print("\nA4 PASS — all categories within floor.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
