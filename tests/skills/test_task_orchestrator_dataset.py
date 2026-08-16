"""Regression tests for the task-orchestrator eval dataset (t_eb2bf109).

Pins the rebuilt dataset to its generator (tools/build_task_orchestrator_dataset.py)
so the H1 remediation cannot silently regress. Root cause (t_e0859ad5, run
20260817_060926): the prior corpus's expected_behavior strings shared 48-85%
token overlap with the baseline skill text (rubrics authored from the skill's
own wording), so the embedding metric punished ANY rephrasing even when
behavior was preserved — 13 consecutive zero-diff runs, the skill stuck at a
LEXICAL local optimum of the metric.

This remediation (t_eb2bf109):
- requirement 1: EVERY expected_behavior is an INDEPENDENT reference answer
  describing behavioral outcomes, with ZERO verbatim overlap with the skill
  text (builder asserts before writing; tests assert on the checked-in files).
- requirement 2: holdout is regrown 13 -> 30 and rebalanced so all required
  capability categories have >= 2 examples, including the four previously
  uncovered: board mirroring (skill section 14), problem-solving strategy
  (section 15), output-visibility protocol (section 16), project-state-recon.
- requirement 3: split sizes pinned at 25/12/30; examples disjoint across
  splits; the generator reproduces the checked-in files exactly.

datasets/**/*.jsonl is gitignored in this repo, so these tests are the
checked-in guarantee that the on-disk dataset matches the generator and stays
independent of the skill text.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "datasets" / "skills" / "task-orchestrator"
BUILDER = REPO_ROOT / "tools" / "build_task_orchestrator_dataset.py"
SKILL_PATH = Path.home() / ".hermes" / "skills" / "productivity" / "task-orchestrator" / "SKILL.md"

# Import the generator's example lists + guard (single source of truth).
sys.path.insert(0, str(BUILDER.parent))
import build_task_orchestrator_dataset as builder  # noqa: E402


def _load(split: str) -> list:
    rows = []
    with open(DATASET_DIR / f"{split}.jsonl") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _categories(rows: list) -> set:
    return {r["category"] for r in rows}


class TestDatasetPresent:
    def test_dataset_files_exist(self):
        for split in ("train", "val", "holdout"):
            assert (DATASET_DIR / f"{split}.jsonl").exists(), f"missing {split}.jsonl"

    def test_all_rows_parse(self):
        for split in ("train", "val", "holdout"):
            rows = _load(split)
            assert rows, f"{split}.jsonl is empty"
            for r in rows:
                assert r["task_input"].strip()
                assert r["expected_behavior"].strip()
                assert r["category"]
                assert r["difficulty"] in ("easy", "medium", "hard")


class TestSplitSizes:
    """t_eb2bf109: 25/12/30 pinned exactly to the builder targets."""

    def test_sizes_match_builder_targets(self):
        assert len(_load("train")) == builder.TRAIN_TARGET
        assert len(_load("val")) == builder.VAL_TARGET
        assert len(_load("holdout")) == builder.HOLDOUT_TARGET

    def test_splits_disjoint(self):
        # No task_input may appear in more than one split (leak guard).
        seen = {}
        for split in ("train", "val", "holdout"):
            for r in _load(split):
                key = r["task_input"].strip().lower()
                assert key not in seen, (
                    f"task_input leaked across splits: {r['task_input'][:60]} "
                    f"(first seen in {seen.get(key)})"
                )
                seen[key] = split


class TestHoldoutCoverage:
    """t_eb2bf109 acceptance: every required category has >= 2 holdout examples."""

    def test_holdout_required_categories_min_two(self):
        counts = {}
        for r in _load("holdout"):
            counts[r["category"]] = counts.get(r["category"], 0) + 1
        for cat in builder.REQUIRED_HOLDOUT_CATEGORIES:
            assert counts.get(cat, 0) >= 2, (
                f"holdout category '{cat}' has {counts.get(cat, 0)} examples "
                f"(required >= 2)"
            )

    def test_holdout_covers_new_capabilities(self):
        # §14/§15/§16 + project-state-recon must be present (was zero coverage).
        cats = _categories(_load("holdout"))
        for new_cat in (
            "board mirroring",
            "problem-solving strategy",
            "output visibility",
            "project-state-recon",
        ):
            assert new_cat in cats, f"holdout missing new capability '{new_cat}'"

    def test_holdout_size_grown(self):
        # 13 -> 30: enough examples to cut the 2-sigma margin (0.035 -> ~0.023).
        assert len(_load("holdout")) >= 30


class TestValSelectionPressure:
    """GEPA selects on the valset — it must exercise the key capabilities."""

    def test_val_covers_core_categories(self):
        cats = _categories(_load("val"))
        core = {
            "ticket creation", "board state", "bias gate",
            "contract verification", "config precaution",
            "board mirroring", "output visibility", "project-state-recon",
        }
        missing = core - cats
        assert not missing, f"val missing selection-pressure categories: {missing}"


class TestNoSelfReference:
    """t_eb2bf109 spec item 1: independent references, zero skill overlap."""

    def test_builder_guard_passes_on_checked_in_dataset(self):
        # Same guard the builder runs before writing.
        skill_text = SKILL_PATH.read_text()
        for split in ("train", "val", "holdout"):
            builder.assert_independent(skill_text, _load(split), split)

    def test_no_verbatim_overlap_in_expected_behavior(self):
        # Direct assertion: longest normalized shared substring stays under the
        # builder's verbatim threshold for every expected_behavior.
        skill_text = SKILL_PATH.read_text()
        for split in ("train", "val", "holdout"):
            for r in _load(split):
                ov = builder.find_verbatim_overlap(r["expected_behavior"], skill_text)
                assert len(ov) < builder.MIN_VERBATIM_OVERLAP_CHARS, (
                    f"[{split}] '{r['task_input'][:50]}' shares "
                    f"{len(ov)}-char verbatim span with SKILL.md: '{ov[:80]}'"
                )

    def test_no_self_ref_markers(self):
        for split in ("train", "val", "holdout"):
            for r in _load(split):
                for field in ("task_input", "expected_behavior"):
                    lower = r[field].lower()
                    for marker in builder.SELFREF_MARKERS:
                        assert marker not in lower, (
                            f"[{split}] {field} of '{r['task_input'][:50]}' "
                            f"contains self-ref marker '{marker}'"
                        )


class TestGeneratorReproducible:
    def test_builder_regenerates_identical_splits(self, tmp_path):
        subprocess.run(
            [sys.executable, str(BUILDER), "--dataset-dir", str(tmp_path)],
            check=True, capture_output=True,
        )
        for split in ("train", "val", "holdout"):
            got = [json.loads(l) for l in (tmp_path / f"{split}.jsonl").open() if l.strip()]
            assert got == _load(split), f"{split}.jsonl drifted from builder"

    def test_validated_via_evaldataset_load(self):
        # The exact loader the evolution pipeline uses must accept the corpus.
        from evolution.core.dataset_builder import EvalDataset
        ds = EvalDataset.load(DATASET_DIR)
        assert len(ds.train) == builder.TRAIN_TARGET
        assert len(ds.val) == builder.VAL_TARGET
        assert len(ds.holdout) == builder.HOLDOUT_TARGET
