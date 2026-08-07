"""Regression tests for the gmail-monitor eval dataset (C1 + t_30543c89).

Pins the expanded dataset to its generator (tools/build_gmail_monitor_dataset.py)
so the expansion cannot silently regress:

- C1 (t_ad534cdc): the valset MUST carry send-email and combined examples
  (selection pressure to preserve the gmail-send section — the root-cause gap
  behind the zero-diff baseline replay, t_d4123480).
- t_30543c89 (this remediation): the dataset was rebuilt from 14/8/5 to
  25/12/13 because the n=5 holdout made the 2-sigma deploy gate impossible to
  clear (run 20260808_040722 rejected even genuinely-better candidates,
  mean_delta -0.261, below_noise_floor). All three splits are now regenerated
  by the builder with real trigger-space examples and ZERO self-referential
  markers.

Datasets/**/*.jsonl is gitignored in this repo, so these tests are the
checked-in guarantee that the on-disk dataset matches the generator and stays
at the required split sizes.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "datasets" / "skills" / "gmail-monitor"
BUILDER = REPO_ROOT / "tools" / "build_gmail_monitor_dataset.py"

# Import the generator's example lists + split targets (single source of truth).
sys.path.insert(0, str(BUILDER.parent))
import build_gmail_monitor_dataset as builder  # noqa: E402

# Self-referential markers that let GEPA fit the eval distribution instead of
# improving the real trigger space (task-orchestrator t_6b63c496 pattern).
SELFREF_MARKERS = ("grill me", "grill-me", "caveman", "explain changes to", "eval dataset")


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
    """t_30543c89 requirement 1: datasets must be >=25/12/13."""

    def test_split_sizes_meet_target(self):
        assert len(_load("train")) >= 25, "train must have >=25 examples"
        assert len(_load("val")) >= 12, "val must have >=12 examples"
        assert len(_load("holdout")) >= 13, "holdout must have >=13 examples"

    def test_sizes_match_builder_targets(self):
        # Builder constants are the canonical target — pin them exactly.
        assert len(_load("train")) == builder.TRAIN_TARGET
        assert len(_load("val")) == builder.VAL_TARGET
        assert len(_load("holdout")) == builder.HOLDOUT_TARGET


class TestSelectionPressure:
    """C1 core: the valset GEPA selects on must exercise the send section."""

    def test_val_has_send_and_combined(self):
        cats = _categories(_load("val"))
        assert "send" in cats, "valset missing send category — no selection pressure for gmail-send section"
        assert "combined" in cats, "valset missing combined category"

    def test_train_has_send_and_combined(self):
        cats = _categories(_load("train"))
        assert "send" in cats
        assert "combined" in cats

    def test_send_examples_reference_gmail_send_script(self):
        for split in ("train", "val"):
            for r in _load(split):
                if r["category"] == "send":
                    assert "gmail-send" in r["expected_behavior"], (
                        f"send example rubric must exercise gmail-send.py: {r['task_input'][:60]}"
                    )


class TestTriggerSpaceCoverage:
    """t_30543c89 requirement 2/4: real trigger-space examples, no self-refs.

    Each category the skill actually serves must appear on every split, and no
    task_input/expected_behavior may carry a self-referential marker.
    """

    EXPECTED_CATEGORIES = {
        "basic", "modification", "search/filter", "output",
        "language", "error handling", "send", "combined",
    }

    def test_each_split_covers_major_categories(self):
        # train + val (the sets GEPA sees) must cover all trigger categories.
        for split in ("train", "val"):
            cats = _categories(_load(split))
            missing = self.EXPECTED_CATEGORIES - cats
            assert not missing, f"{split} missing trigger-space categories: {missing}"

    def test_no_self_referential_markers(self):
        for split in ("train", "val", "holdout"):
            blob = json.dumps(_load(split)).lower()
            for m in SELFREF_MARKERS:
                assert m not in blob, f"self-referential marker '{m}' in {split}.jsonl"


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
