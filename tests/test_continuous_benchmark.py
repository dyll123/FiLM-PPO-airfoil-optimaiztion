import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.optimization.continuous_benchmark import (
    REGIME_INTERPOLATION,
    REGIME_JOINT,
    REGIME_SINGLE,
    SCHEMA_VERSION,
    build_baseline_subset,
    generate_condition_splits,
    load_protocol,
    sha256_file,
    validate_condition_rows,
    write_condition_csv,
)
from src.optimization.continuous_evaluation import (
    checkpoint_rank,
    engineering_success,
    select_policy_design,
)


def fake_points(count, *, dimension, seed):
    return np.random.default_rng(seed).random((count, dimension))


class ContinuousBenchmarkTests(unittest.TestCase):
    @patch("src.optimization.continuous_benchmark._sobol_points", side_effect=fake_points)
    def test_generation_has_frozen_regime_counts_and_valid_conditions(self, _mock):
        validation, test = generate_condition_splits(
            baseline_cl=0.7531,
            sampling_seed=20260714,
            validation_per_regime=2,
            test_interpolation=3,
            test_single=4,
            test_joint=5,
        )
        validate_condition_rows(validation, expected_split="validation")
        validate_condition_rows(test, expected_split="test")
        self.assertEqual(len(validation), 6)
        self.assertEqual(len(test), 12)
        self.assertEqual(sum(row["regime"] == REGIME_INTERPOLATION for row in test), 3)
        self.assertEqual(sum(row["regime"] == REGIME_SINGLE for row in test), 4)
        self.assertEqual(sum(row["regime"] == REGIME_JOINT for row in test), 5)
        self.assertTrue(all(not row["extrapolated_variables"] for row in test[:3]))
        self.assertTrue(
            all(len(row["extrapolated_variables"].split("+")) == 1 for row in test if row["regime"] == REGIME_SINGLE)
        )
        self.assertTrue(
            all(len(row["extrapolated_variables"].split("+")) >= 2 for row in test if row["regime"] == REGIME_JOINT)
        )

    @patch("src.optimization.continuous_benchmark._sobol_points", side_effect=fake_points)
    def test_baseline_subset_is_selected_from_each_regime_without_results(self, _mock):
        _, test = generate_condition_splits(
            baseline_cl=0.7531,
            sampling_seed=7,
            validation_per_regime=1,
            test_interpolation=4,
            test_single=4,
            test_joint=4,
        )
        subset = build_baseline_subset(test, per_regime=2)
        validate_condition_rows(subset, expected_split="baseline_subset")
        self.assertEqual(len(subset), 6)
        for regime in (REGIME_INTERPOLATION, REGIME_SINGLE, REGIME_JOINT):
            self.assertEqual(sum(row["regime"] == regime for row in subset), 2)
        source_ids = {row["condition_id"] for row in test}
        self.assertTrue(all(row["source_condition_id"] in source_ids for row in subset))

    @patch("src.optimization.continuous_benchmark._sobol_points", side_effect=fake_points)
    def test_protocol_hash_verification_detects_post_hoc_edit(self, _mock):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, test = generate_condition_splits(
                baseline_cl=0.7531,
                sampling_seed=9,
                validation_per_regime=1,
                test_interpolation=1,
                test_single=1,
                test_joint=1,
            )
            csv_path = root / "test_conditions.csv"
            write_condition_csv(csv_path, test)
            protocol_path = root / "protocol.json"
            protocol_path.write_text(
                json.dumps(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "file_sha256": {csv_path.name: sha256_file(csv_path)},
                    }
                ),
                encoding="utf-8",
            )
            load_protocol(protocol_path, verify_hashes=True)
            csv_path.write_text(csv_path.read_text(encoding="utf-8-sig") + "\n", encoding="utf-8-sig")
            with self.assertRaises(RuntimeError):
                load_protocol(protocol_path, verify_hashes=True)

    def test_checkpoint_rank_uses_earliest_step_only_after_metric_ties(self):
        early = {
            "engineering_success_rate": 0.8,
            "median_design_score": 10.0,
            "q05_design_score": 1.0,
            "checkpoint_timestep": 100000,
        }
        late = dict(early, checkpoint_timestep=200000)
        self.assertGreater(checkpoint_rank(early), checkpoint_rank(late))
        improved = dict(late, engineering_success_rate=0.81)
        self.assertGreater(checkpoint_rank(improved), checkpoint_rank(early))

    def test_single_rollout_selection_uses_design_score_with_engineering_gate(self):
        result = {
            "trajectory": [
                {
                    "step": 1,
                    "reward": 100.0,
                    "ld_mean": 140.0,
                    "q_area": 48.0,
                    "cl_error_rel": 0.0,
                    "aero_valid": True,
                },
                {
                    "step": 2,
                    "reward": 80.0,
                    "ld_mean": 120.0,
                    "q_area": 49.5,
                    "cl_error_rel": 0.01,
                    "aero_valid": True,
                },
                {
                    "step": 3,
                    "reward": 90.0,
                    "ld_mean": 121.0,
                    "q_area": 49.6,
                    "cl_error_rel": 0.01,
                    "aero_valid": True,
                },
            ]
        }
        design, success = select_policy_design(result)
        self.assertTrue(success)
        self.assertEqual(design["step"], 3)
        self.assertTrue(engineering_success(design))


if __name__ == "__main__":
    unittest.main()
