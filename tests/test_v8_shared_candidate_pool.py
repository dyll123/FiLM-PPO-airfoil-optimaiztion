from __future__ import annotations

import unittest
from collections import Counter

import numpy as np

from src.optimization import shared_candidate_pool as selector
from src.optimization import v8_shared_pool_benchmark as benchmark
from src.optimization.v7_continuous_benchmark import (
    REGIMES,
    ROW_KIND_COVERAGE,
    ROW_KIND_PREFERENCE,
)


def candidate(
    identifier: str,
    ld_quality: float,
    area_quality: float,
    *,
    feasible: bool = True,
    cl_error_rel: float = 0.0,
) -> dict:
    return {
        "candidate_id": identifier,
        "params": [],
        "aero_valid": True,
        "engineering_feasible": feasible,
        "cl_error_rel": cl_error_rel,
        "area_target_error_normalized": 0.0,
        "ld_quality": ld_quality,
        "area_quality": area_quality,
    }


class SharedCandidateSelectorTests(unittest.TestCase):
    def test_shared_linear_selector_is_monotonic(self):
        candidates = [
            candidate("area", 0.20, 0.95),
            candidate("middle", 0.58, 0.72),
            candidate("ld", 0.92, 0.25),
            candidate("dominated", 0.10, 0.10),
        ]
        result = selector.select_for_weights(candidates, (0.1, 0.3, 0.5, 0.7, 0.9))
        report = selector.monotonicity_report(result["selections"])
        self.assertTrue(report["both_monotonic"])
        self.assertTrue(report["ld_strict_endpoint_response"])
        self.assertTrue(report["area_strict_endpoint_response"])
        self.assertGreaterEqual(report["distinct_selected_candidates"], 2)
        self.assertEqual(len(result["prepared_pool"]["pareto_candidates"]), 3)

    def test_feasible_filter_precedes_preference_selection(self):
        candidates = [
            candidate("feasible", 0.4, 0.4),
            candidate("infeasible", 1.0, 1.0, feasible=False, cl_error_rel=0.10),
        ]
        result = selector.select_for_weights(candidates, (0.1, 0.9))
        self.assertEqual(
            result["prepared_pool"]["eligibility_rule_used"], "engineering_feasible"
        )
        self.assertTrue(
            all(row["candidate_id"] == "feasible" for row in result["selections"])
        )

    def test_infeasible_pool_uses_only_minimum_violation_tier(self):
        candidates = [
            candidate("near", 0.3, 0.4, feasible=False, cl_error_rel=0.021),
            candidate("far", 1.0, 1.0, feasible=False, cl_error_rel=0.08),
        ]
        prepared = selector.prepare_candidate_pool(candidates)
        self.assertEqual(
            prepared["eligibility_rule_used"], "minimum_constraint_violation_fallback"
        )
        self.assertEqual([row["candidate_id"] for row in prepared["pareto_candidates"]], ["near"])

    def test_frozen_online_budget(self):
        budget = selector.shared_pool_budget(base_requirement_count=54)
        self.assertEqual(budget["rollouts_per_pool"], 15)
        self.assertEqual(budget["rollout_count"], 810)
        self.assertEqual(budget["max_aero_solver_calls_per_rollout"], 41)
        self.assertEqual(budget["maximum_online_aero_solver_calls"], 33213)


class V8FinalBenchmarkTests(unittest.TestCase):
    def test_latin_hypercube_uses_every_stratum_once(self):
        count = 17
        points = benchmark.latin_hypercube_points(count, dimension=4, seed=123)
        self.assertEqual(points.shape, (count, 4))
        self.assertTrue(np.all((points >= 0.0) & (points < 1.0)))
        for column in range(points.shape[1]):
            strata = np.floor(points[:, column] * count).astype(int)
            self.assertEqual(sorted(strata.tolist()), list(range(count)))

    def test_final_counts_shared_pools_and_grouped_baseline(self):
        rows = benchmark.generate_final_test_rows(baseline_cl=0.7531, sampling_seed=20260731)
        self.assertEqual(len(rows), 90)
        self.assertEqual(benchmark.unique_base_requirement_count(rows), 54)
        self.assertEqual(
            Counter(row["row_kind"] for row in rows),
            {ROW_KIND_COVERAGE: 45, ROW_KIND_PREFERENCE: 45},
        )
        subset = benchmark.build_grouped_baseline_subset(rows, groups_per_regime=1)
        self.assertEqual(len(subset), 15)
        self.assertEqual(benchmark.unique_base_requirement_count(subset), 3)
        self.assertEqual(Counter(row["regime"] for row in subset), {regime: 5 for regime in REGIMES})
        group_counts = Counter(row["group_id"] for row in subset)
        self.assertEqual(len(group_counts), 3)
        self.assertTrue(all(count == 5 for count in group_counts.values()))

    def test_new_seed_does_not_duplicate_consumed_conditions(self):
        old = benchmark.generate_final_test_rows(baseline_cl=0.7531, sampling_seed=20260721)
        new = benchmark.generate_final_test_rows(baseline_cl=0.7531, sampling_seed=20260731)
        self.assertGreater(benchmark.validate_final_separation(new, old), 0.0)


if __name__ == "__main__":
    unittest.main()
