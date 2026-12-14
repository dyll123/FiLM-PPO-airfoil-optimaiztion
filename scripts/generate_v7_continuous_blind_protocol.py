"""Generate and freeze the v7 continuous-condition blind-test protocol."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.v7_continuous_benchmark import (
    EXTRAPOLATION_SUPPORT,
    REGIMES,
    ROW_KIND_COVERAGE,
    ROW_KIND_PREFERENCE,
    SCHEMA_VERSION,
    TRAINING_SUPPORT,
    build_baseline_subset,
    generate_test_rows,
    nearest_training_grid_distance,
    sha256_file,
    validate_condition_rows,
    write_condition_csv,
    write_json_atomic,
)


def project_path(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def _unique_sorted(values: Sequence[float]) -> list[float]:
    return sorted({round(float(value), 12) for value in values})


def infer_training_protocol(path: Path) -> tuple[float, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    pool = list(summary.get("condition_pool") or [])
    if len(pool) != 135:
        raise ValueError(f"Expected the v7 135-condition pool, found {len(pool)}")

    target_levels = _unique_sorted([row["target_cl"] for row in pool])
    if len(target_levels) != 9:
        raise ValueError(f"Expected nine target-Cl levels, found {target_levels}")
    baseline_cl = float(target_levels[4])
    cl_scales = _unique_sorted([value / baseline_cl for value in target_levels])
    ld_levels = _unique_sorted([row["ld_ratio"] for row in pool])
    area_pairs = sorted(
        {
            (round(float(row["area_min_ratio"]), 12), round(float(row["area_max_ratio"]), 12))
            for row in pool
        }
    )
    expected_cl = [float(value) for value in TRAINING_SUPPORT["cl_scale"]["levels"]]
    expected_ld = [float(value) for value in TRAINING_SUPPORT["ld_weight"]["levels"]]
    expected_pairs = [(1.00, 1.02), (1.01, 1.03), (1.02, 1.04)]
    if not all(math.isclose(a, b, abs_tol=1e-10) for a, b in zip(cl_scales, expected_cl)):
        raise ValueError(f"Unexpected Cl-scale training support: {cl_scales}")
    if ld_levels != expected_ld or area_pairs != expected_pairs:
        raise ValueError(
            f"Unexpected weight/area training support: weights={ld_levels}, area_pairs={area_pairs}"
        )

    configuration = {
        "training_seed": int(summary.get("seed", 0)),
        "condition_count": len(pool),
        "target_cl_levels": target_levels,
        "cl_scale_levels": cl_scales,
        "ld_weight_levels": ld_levels,
        "area_ratio_pairs": [list(pair) for pair in area_pairs],
        "reward_mode": summary.get("reward_mode"),
        "design_score_quality_floor": summary.get("design_score_quality_floor"),
        "cl_gate_power": summary.get("cl_gate_power"),
        "constraint_combination": summary.get("constraint_combination"),
        "cl_violation_penalty": summary.get("cl_violation_penalty"),
        "area_violation_penalty": summary.get("area_violation_penalty"),
    }
    expected_configuration = {
        "reward_mode": "tchebycheff",
        "design_score_quality_floor": 0.5,
        "cl_gate_power": 2.0,
        "constraint_combination": "additive",
        "cl_violation_penalty": 25.0,
        "area_violation_penalty": 25.0,
    }
    for key, expected in expected_configuration.items():
        actual = configuration[key]
        if isinstance(expected, float):
            if actual is None or not math.isclose(float(actual), expected, abs_tol=1e-12):
                raise ValueError(f"Training summary has {key}={actual!r}, expected {expected!r}")
        elif actual != expected:
            raise ValueError(f"Training summary has {key}={actual!r}, expected {expected!r}")
    return baseline_cl, configuration


def _counts(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    return {
        str(value): sum(str(row[key]) == str(value) for row in rows)
        for value in sorted({str(row[key]) for row in rows})
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-summary",
        default="results/reviewer_revision_v7_additive_constraint_pilot/seed_0/training_summary.json",
    )
    parser.add_argument(
        "--output-dir",
        default="results/reviewer_revision_v7_additive_constraint_pilot/continuous_blind_v7",
    )
    parser.add_argument("--sampling-seed", type=int, default=20260721)
    parser.add_argument("--baseline-per-regime", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    training_summary = project_path(args.training_summary)
    output_dir = project_path(args.output_dir)
    outputs = {
        "blind_conditions.csv": output_dir / "blind_conditions.csv",
        "baseline_subset.csv": output_dir / "baseline_subset.csv",
        "protocol.json": output_dir / "protocol.json",
    }
    evaluation_artifacts = [
        output_dir / "policy_evaluation",
        output_dir / "traditional_baselines",
    ]
    if any(path.exists() for path in evaluation_artifacts):
        raise SystemExit(
            "The v7 blind protocol cannot be regenerated after policy or baseline evaluation has begun."
        )
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not args.force:
        raise SystemExit(
            "Refusing to overwrite an existing frozen v7 benchmark. "
            "Use --force only before any blind evaluation has run:\n"
            + "\n".join(str(path) for path in existing)
        )

    baseline_cl, training_configuration = infer_training_protocol(training_summary)
    test_rows = generate_test_rows(baseline_cl=baseline_cl, sampling_seed=int(args.sampling_seed))
    baseline_rows = build_baseline_subset(test_rows, per_regime=int(args.baseline_per_regime))
    validate_condition_rows(test_rows, expected_split="test")
    validate_condition_rows(baseline_rows, expected_split="baseline_subset")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_condition_csv(outputs["blind_conditions.csv"], test_rows)
    write_condition_csv(outputs["baseline_subset.csv"], baseline_rows)
    csv_hashes = {
        filename: sha256_file(path)
        for filename, path in outputs.items()
        if filename.endswith(".csv")
    }
    protocol = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_before_blind_evaluation",
        "training_summary": str(training_summary),
        "training_summary_sha256": sha256_file(training_summary),
        "baseline_cl": baseline_cl,
        "training_configuration": training_configuration,
        "training_support": TRAINING_SUPPORT,
        "extrapolation_support": EXTRAPOLATION_SUPPORT,
        "sampling": {
            "method": "scrambled_sobol",
            "seed": int(args.sampling_seed),
            "condition_count": len(test_rows),
            "counts_by_row_kind": _counts(test_rows, "row_kind"),
            "counts_by_regime": _counts(test_rows, "regime"),
            "paired_preference_group_count": len(
                {row["group_id"] for row in test_rows if row["row_kind"] == ROW_KIND_PREFERENCE}
            ),
            "paired_preferences_per_group": 5,
            "minimum_normalized_distance_to_135_training_grid": min(
                nearest_training_grid_distance(row) for row in test_rows
            ),
            "coverage_definition": {
                ROW_KIND_COVERAGE: "21 interpolation + 12 single-variable + 12 joint-extrapolation rows",
                ROW_KIND_PREFERENCE: "nine fixed requirement groups x five unseen continuous weights",
            },
        },
        "baseline_subset_selection": {
            "method": "deterministic_maximin_in_normalized_condition_coordinates",
            "performance_values_used": False,
            "per_regime": int(args.baseline_per_regime),
            "condition_count": len(baseline_rows),
        },
        "fixed_policy": {
            "training_seeds": [0, 1, 2],
            "checkpoint_timestep": 75000,
            "checkpoint_selection_source": "pre-blind fixed-grid diagnostic",
            "rollouts_per_seed_condition": 1,
            "deterministic": True,
            "random_start": False,
            "best_of_n": False,
            "checkpoint_hashes_recorded_before_first_rollout": True,
        },
        "traditional_baselines": {
            "methods": ["nsga2", "moead"],
            "algorithm_seeds": [0, 1, 2],
            "population_size": 100,
            "generations": 10,
            "nominal_function_evaluations_per_run": 1000,
            "nsga2_crossover_probability": 0.9,
            "nsga2_crossover_eta": 15.0,
            "nsga2_mutation_probability": "1 / number_of_CST_parameters",
            "nsga2_mutation_eta": 20.0,
            "representative_selection": "maximum v7 design score over true optimizer evaluation history",
            "final_population_eligible_for_selection": False,
        },
        "engineering_success": {
            "aerodynamic_solution_finite": True,
            "absolute_relative_cl_error_max": 0.02,
            "area_inside_requested_interval": True,
            "q_area_49_is_primary_success": False,
        },
        "high_quality_secondary_metric": "engineering success AND q_area>=49",
        "post_hoc_policy": {
            "condition_removal": False,
            "checkpoint_reselection": False,
            "reward_retuning_after_blind_test": False,
        },
        "file_sha256": csv_hashes,
    }
    write_json_atomic(outputs["protocol.json"], protocol)

    print(f"Frozen v7 blind protocol: {output_dir}")
    print(f"Baseline Cl: {baseline_cl:.8f}")
    print(f"Blind conditions: {len(test_rows)}")
    print(f"Traditional-baseline subset: {len(baseline_rows)}")
    print(f"Rows by kind: {_counts(test_rows, 'row_kind')}")
    print(f"Rows by regime: {_counts(test_rows, 'regime')}")
    for filename, digest in csv_hashes.items():
        print(f"SHA-256 {filename}: {digest}")


if __name__ == "__main__":
    main()
