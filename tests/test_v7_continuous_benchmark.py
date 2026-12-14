from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.optimization import v7_continuous_benchmark as benchmark


def deterministic_points(count: int, *, dimension: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random((count, dimension))


class V7ContinuousBenchmarkTests(unittest.TestCase):
    def generate(self):
        with patch.object(benchmark, "_sobol_points", side_effect=deterministic_points):
            return benchmark.generate_test_rows(baseline_cl=0.7531, sampling_seed=20260721)

    def test_frozen_design_counts_and_regimes(self):
        rows = self.generate()
        self.assertEqual(len(rows), 90)
        self.assertGreater(min(benchmark.nearest_training_grid_distance(row) for row in rows), 0.0)
        self.assertEqual(
            Counter(row["row_kind"] for row in rows),
            {
                benchmark.ROW_KIND_COVERAGE: 45,
                benchmark.ROW_KIND_PREFERENCE: 45,
            },
        )
        self.assertEqual(
            Counter(row["regime"] for row in rows),
            {
                benchmark.REGIME_INTERPOLATION: 36,
                benchmark.REGIME_SINGLE: 27,
                benchmark.REGIME_JOINT: 27,
            },
        )

    def test_paired_groups_have_five_ordered_unseen_weights(self):
        rows = [row for row in self.generate() if row["row_kind"] == benchmark.ROW_KIND_PREFERENCE]
        groups = {}
        for row in rows:
            groups.setdefault(row["group_id"], []).append(row)
        self.assertEqual(len(groups), 9)
        training_anchors = benchmark.TRAINING_SUPPORT["ld_weight"]["levels"]
        for members in groups.values():
            ordered = sorted(members, key=lambda row: row["weight_rank"])
            weights = [row["ld_weight"] for row in ordered]
            self.assertEqual(len(weights), 5)
            self.assertTrue(all(right > left for left, right in zip(weights, weights[1:])))
            self.assertFalse(
                any(abs(weight - anchor) <= 1e-10 for weight in weights for anchor in training_anchors)
            )

    def test_single_and_joint_coverage_are_balanced_by_variable(self):
        coverage = [row for row in self.generate() if row["row_kind"] == benchmark.ROW_KIND_COVERAGE]
        single = [row for row in coverage if row["regime"] == benchmark.REGIME_SINGLE]
        joint = [row for row in coverage if row["regime"] == benchmark.REGIME_JOINT]
        self.assertEqual(Counter(row["extrapolated_variables"] for row in single), {
            "cl_scale": 4,
            "ld_weight": 4,
            "area_target_ratio": 4,
        })
        self.assertEqual(Counter(row["extrapolated_variables"] for row in joint), {
            "cl_scale+ld_weight": 4,
            "cl_scale+area_target_ratio": 4,
            "ld_weight+area_target_ratio": 4,
        })

    def test_baseline_subset_and_csv_roundtrip(self):
        rows = self.generate()
        subset = benchmark.build_baseline_subset(rows, per_regime=4)
        self.assertEqual(len(subset), 12)
        self.assertEqual(Counter(row["regime"] for row in subset), {regime: 4 for regime in benchmark.REGIMES})
        self.assertTrue(all(row["source_condition_id"] for row in subset))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conditions.csv"
            benchmark.write_condition_csv(path, subset)
            restored = benchmark.read_condition_csv(path)
            benchmark.validate_condition_rows(restored, expected_split="baseline_subset")
            self.assertEqual(
                [row["source_condition_id"] for row in restored],
                [row["source_condition_id"] for row in subset],
            )


if __name__ == "__main__":
    unittest.main()
