"""Regression tests for the short-form-video eval dataset (t_20b37b5c).

Pins the rebuilt dataset to its generator (tools/build_short_form_video_dataset.py)
so the expansion cannot silently regress. Root cause (t_452828c4): the prior
corpus was train/val/holdout = 10/5/5 of largely self-referential, procedural
examples, and the n=5 holdout's 2-sigma noise floor (~0.126) sat above every
genuine candidate margin (observed mean_delta 0.042) — so every real rewrite
was rejected as "below_noise_floor" and only the identity proposal survived,
replaying the baseline byte-for-byte (+0.000, six consecutive no-ops).

This remediation (t_20b37b5c):
- requirement 1: rebuild all three splits to >=25/12/13 (currently 25/12/13)
  with REAL trigger-space examples that cover the skill's actual task range
  (batch generation, Remotion, narration sync, forex/macro briefs, scene
  planning, ByteByteGo, cost, upload/policy, thumbnails, captions, bilingual,
  retention monitoring, multi-style) and ZERO self-referential markers.
- requirement 2: the valset GEPA selects on MUST carry the five required
  trigger groups (batch generation, Remotion/narration-sync, forex grid,
  scene planning, ByteByteGo) so selection pressure is preserved on the
  corresponding skill sections.

datasets/**/*.jsonl is gitignored in this repo, so these tests are the
checked-in guarantee that the on-disk dataset matches the generator and stays
at the required split sizes.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "datasets" / "skills" / "short-form-video"
BUILDER = REPO_ROOT / "tools" / "build_short_form_video_dataset.py"

# Import the generator's example lists + split targets (single source of truth).
sys.path.insert(0, str(BUILDER.parent))
import build_short_form_video_dataset as builder  # noqa: E402

# Self-referential / rote-recall markers that let GEPA fit the eval
# distribution instead of improving the real trigger space. Must match builder.
SELFREF_MARKERS = (
    "grill me", "grill-me", "caveman", "explain changes to", "eval dataset",
    "the skill", "per the skill", "scripts/batch_generator.py",
    "build_test_short.py", "scrape_retention.py", "the workflow", "reference",
)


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


class TestSplitSizes:
    """t_20b37b5c requirement 1: datasets must be >=25/12/13."""

    def test_split_sizes_meet_minimum(self):
        assert len(_load("train")) >= 25, "train must have >=25 examples"
        assert len(_load("val")) >= 12, "val must have >=12 examples"
        assert len(_load("holdout")) >= 13, "holdout must have >=13 examples"

    def test_sizes_match_builder_targets(self):
        # Builder constants are the canonical target — pin them exactly.
        assert len(_load("train")) == builder.TRAIN_TARGET
        assert len(_load("val")) == builder.VAL_TARGET
        assert len(_load("holdout")) == builder.HOLDOUT_TARGET


class TestRequiredTriggerCoverage:
    """t_20b37b5c requirement 1: the five mandated trigger groups (batch
    generation, Remotion/narration-sync, forex/macro briefs, scene planning,
    ByteByteGo) must appear on the sets GEPA sees (train + val)."""

    REQUIRED = {
        "batch generation", "remotion", "narration sync",
        "forex brief", "scene planning", "bytebytego",
    }

    def test_train_covers_all_required_groups(self):
        cats = _categories(_load("train"))
        missing = self.REQUIRED - cats
        assert not missing, f"train missing required trigger groups: {missing}"

    def test_val_covers_all_required_groups(self):
        # Selection pressure on the valset — GEPA selects here.
        cats = _categories(_load("val"))
        missing = self.REQUIRED - cats
        assert not missing, f"val missing required trigger groups: {missing}"


class TestTriggerSpaceCoverage:
    """t_20b37b5c requirement 1/2: real trigger-space examples, no self-refs."""

    # The skill's broader task range; must be represented across the corpus.
    BROAD_CATEGORIES = {
        "scene planning", "batch generation", "remotion", "narration sync",
        "forex brief", "bytebytego", "cost", "upload", "policy",
        "thumbnail", "caption", "bilingual", "monitoring", "multi-style",
    }

    def test_train_and_val_cover_broad_trigger_space(self):
        all_cats = _categories(_load("train")) | _categories(_load("val"))
        under = self.BROAD_CATEGORIES - all_cats
        assert not under, f"train+val missing broad trigger categories: {under}"

    def test_no_self_referential_markers(self):
        for split in ("train", "val", "holdout"):
            blob = json.dumps(_load(split)).lower()
            for m in SELFREF_MARKERS:
                assert m not in blob, f"self-referential marker '{m}' in {split}.jsonl"

    def test_validated_via_evaldataset_load(self):
        # The exact loader the evolution pipeline uses must accept the corpus.
        from evolution.core.dataset_builder import EvalDataset
        ds = EvalDataset.load(DATASET_DIR)
        assert len(ds.train) == len(_load("train"))
        assert len(ds.val) == len(_load("val"))
        assert len(ds.holdout) == len(_load("holdout"))


class TestGeneratorReproducible:
    def test_builder_regenerates_identical_splits(self, tmp_path):
        # The generator must reproduce all checked-in files exactly.
        subprocess.run(
            [sys.executable, str(BUILDER), "--dataset-dir", str(tmp_path)],
            check=True, capture_output=True,
        )
        for split in ("train", "val", "holdout"):
            got = [json.loads(l) for l in (tmp_path / f"{split}.jsonl").open() if l.strip()]
            assert got == _load(split), f"{split}.jsonl drifted from builder"
