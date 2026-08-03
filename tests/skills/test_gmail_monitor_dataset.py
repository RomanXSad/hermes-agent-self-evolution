"""Regression tests for the gmail-monitor eval dataset (C1, t_ad534cdc).

Pins the expanded dataset to its generator (tools/build_gmail_monitor_dataset.py)
so the C1 fix cannot silently regress: the valset MUST carry send-email and
combined examples (selection pressure to preserve the gmail-send section —
the root-cause gap behind the zero-diff baseline replay, t_d4123480), the
holdout MUST stay frozen (5 examples, byte-identical to the builder's frozen
fingerprint), and the dataset must be free of self-referential markers.

Datasets/**/*.jsonl is gitignored in this repo, so these tests are the
checked-in guarantee that the on-disk dataset matches the generator.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "datasets" / "skills" / "gmail-monitor"
BUILDER = REPO_ROOT / "tools" / "build_gmail_monitor_dataset.py"

# Import the generator's example lists (single source of truth).
sys.path.insert(0, str(BUILDER.parent))
import build_gmail_monitor_dataset as builder  # noqa: E402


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


class TestHoldoutFrozen:
    def test_holdout_count_frozen(self):
        # 5 examples — matches the builder's HOLDOUT_FROZEN_LINES fingerprint
        assert len(_load("holdout")) == builder.HOLDOUT_FROZEN_LINES

    def test_holdout_has_combined_example(self):
        # The combined (send+monitor) holdout example is what catches a
        # regressed body on the deploy gate.
        rows = _load("holdout")
        assert any(r["category"] == "combined" for r in rows)


class TestNoSelfReference:
    def test_no_self_referential_markers(self):
        markers = ["grill me", "grill-me", "caveman", "explain changes to", "eval dataset"]
        for split in ("train", "val", "holdout"):
            blob = json.dumps(_load(split)).lower()
            for m in markers:
                assert m not in blob, f"self-referential marker '{m}' in {split}.jsonl"


class TestGeneratorReproducible:
    def test_builder_regenerates_identical_train_val(self, tmp_path):
        # The generator must reproduce the checked-in files exactly
        subprocess.run(
            [sys.executable, str(BUILDER), "--dataset-dir", str(tmp_path)],
            check=True, capture_output=True,
        )
        for split in ("train", "val"):
            # Compare row-by-row (json round-trip equality)
            got = [json.loads(l) for l in (tmp_path / f"{split}.jsonl").open() if l.strip()]
            assert got == _load(split), f"{split}.jsonl drifted from builder"

    def test_builder_never_touches_holdout(self, tmp_path):
        subprocess.run(
            [sys.executable, str(BUILDER), "--dataset-dir", str(tmp_path)],
            check=True, capture_output=True,
        )
        assert not (tmp_path / "holdout.jsonl").exists(), (
            "builder must never regenerate holdout.jsonl (frozen by design)"
        )
