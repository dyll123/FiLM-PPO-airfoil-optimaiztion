"""Freeze the shared-candidate method, its budget, and a new final blind set."""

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

from scripts.generate_v7_continuous_blind_protocol import infer_training_protocol
from src.optimization.continuous_benchmark import sha256_file, write_json_atomic
from src.optimization.shared_candidate_pool import (
    DEFAULT_MAX_EPISODE_STEPS,
    PROPOSAL_LD_WEIGHTS,
    SCHEMA_VERSION as SELECTOR_SCHEMA_VERSION,
    shared_pool_budget,
)
from src.optimization.v7_continuous_benchmark import (
    EXTRAPOLATION_SUPPORT,
    REGIMES,
    ROW_KIND_COVERAGE,
    ROW_KIND_PREFERENCE,
    TRAINING_SUPPORT,
    nearest_training_grid_distance,
    read_condition_csv,
    validate_condition_rows,
    write_condition_csv,
)
from src.optimization.v8_shared_pool_benchmark import (
    SAMPLING_METHOD,
    SCHEMA_VERSION,
    build_grouped_baseline_subset,
    generate_final_test_rows,
    unique_base_requirement_count,
    validate_final_separation,
)


def project_path(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _counts(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    return {
        str(value): sum(str(row[key]) == str(value) for row in rows)
        for value in sorted({str(row[key]) for row in rows})
    }


def estimate_pretraining_budget(history_path: Path, timestep: int) -> dict[str, Any]:
    with history_path.open("r", encoding="utf-8") as handle:
        history = json.load(handle)
    cumulative = 0
    completed = 0
    for raw_length in history.get("episode_lengths", []):
        cumulative += int(raw_length)
        if cumulative <= int(timestep):
            completed += 1
        else:
            break
    reset_calls = 1 + completed
    estimated_calls = int(timestep) + 1 + reset_calls
    return {
        "history_path": portable_path(history_path),
        "history_sha256": sha256_file(history_path),
        "checkpoint_timestep": int(timestep),
        "environment_step_evaluations": int(timestep),
        "completed_episodes_by_checkpoint": completed,
        "initial_environment_evaluations": 1,
        "reset_evaluations": reset_calls,
        "estimated_training_aero_solver_calls": estimated_calls,
        "assumption": "one alpha=4deg aerodynamic attempt per step/reset/environment initialization",
    }


def load_frozen_checkpoint_identity(manifest_path: Path) -> dict[str, Any]:
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("training_seeds") != [0, 1, 2]:
        raise ValueError("The consumed v7 manifest does not contain policy seeds 0, 1, 2")
    if int(manifest.get("checkpoint_timestep", -1)) != 75000:
        raise ValueError("The consumed v7 manifest did not freeze the 75k checkpoint")
    hashes = manifest.get("checkpoint_sha256") or {}
    if set(hashes) != {"0", "1", "2"}:
        raise ValueError("Checkpoint hashes for all three policy seeds are required")
    return {
        "source_manifest": portable_path(manifest_path),
        "source_manifest_sha256": sha256_file(manifest_path),
        "training_seeds": [0, 1, 2],
        "checkpoint_timestep": 75000,
        "checkpoint_sha256": {seed: str(hashes[seed]) for seed in ("0", "1", "2")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-summary",
        default="results/reviewer_revision_v7_additive_constraint_pilot/seed_0/training_summary.json",
    )
    parser.add_argument(
        "--training-results-root",
        default="results/reviewer_revision_v7_additive_constraint_pilot",
    )
    parser.add_argument(
        "--checkpoint-manifest",
        default=(
            "results/reviewer_revision_v7_additive_constraint_pilot/continuous_blind_v7/"
            "policy_evaluation/evaluation_manifest.json"
        ),
    )
    parser.add_argument(
        "--consumed-blind-conditions",
        default=(
            "results/reviewer_revision_v7_additive_constraint_pilot/continuous_blind_v7/"
            "blind_conditions.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="results/reviewer_revision_v8_shared_pool_final/final_blind",
    )
    parser.add_argument("--sampling-seed", type=int, default=20260731)
    parser.add_argument("--baseline-groups-per-regime", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    training_summary = project_path(args.training_summary)
    training_results_root = project_path(args.training_results_root)
    checkpoint_manifest = project_path(args.checkpoint_manifest)
    consumed_conditions_path = project_path(args.consumed_blind_conditions)
    output_dir = project_path(args.output_dir)
    outputs = {
        "final_blind_conditions.csv": output_dir / "final_blind_conditions.csv",
        "baseline_group_subset.csv": output_dir / "baseline_group_subset.csv",
        "protocol.json": output_dir / "protocol.json",
    }
    protected_artifacts = [
        output_dir / "policy_evaluation",
        output_dir / "traditional_baselines",
    ]
    if any(path.exists() for path in protected_artifacts):
        raise SystemExit("Final blind protocol cannot be regenerated after evaluation has begun")
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not args.force:
        raise SystemExit(
            "Refusing to overwrite a frozen final benchmark. Existing files:\n"
            + "\n".join(str(path) for path in existing)
        )

    baseline_cl, training_configuration = infer_training_protocol(training_summary)
    checkpoint_identity = load_frozen_checkpoint_identity(checkpoint_manifest)
    consumed_rows = read_condition_csv(consumed_conditions_path)
    validate_condition_rows(consumed_rows, expected_split="test")
    final_rows = generate_final_test_rows(
        baseline_cl=baseline_cl, sampling_seed=int(args.sampling_seed)
    )
    separation = validate_final_separation(final_rows, consumed_rows)
    baseline_rows = build_grouped_baseline_subset(
        final_rows, groups_per_regime=int(args.baseline_groups_per_regime)
    )
    validate_condition_rows(final_rows, expected_split="test")
    validate_condition_rows(baseline_rows, expected_split="baseline_subset")

    base_requirement_count = unique_base_requirement_count(final_rows)
    baseline_base_requirement_count = unique_base_requirement_count(baseline_rows)
    full_policy_budget = shared_pool_budget(base_requirement_count=base_requirement_count)
    subset_policy_budget = shared_pool_budget(
        base_requirement_count=baseline_base_requirement_count
    )
    pretraining_by_seed = {}
    for seed in checkpoint_identity["training_seeds"]:
        history_path = training_results_root / f"seed_{seed}" / "training_history.json"
        pretraining_by_seed[str(seed)] = estimate_pretraining_budget(history_path, 75000)
    total_pretraining_calls = sum(
        int(item["estimated_training_aero_solver_calls"])
        for item in pretraining_by_seed.values()
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_condition_csv(outputs["final_blind_conditions.csv"], final_rows)
    write_condition_csv(outputs["baseline_group_subset.csv"], baseline_rows)
    csv_hashes = {
        filename: sha256_file(path)
        for filename, path in outputs.items()
        if filename.endswith(".csv")
    }

    baseline_methods = ["nsga2", "moead"]
    algorithm_seeds = [0, 1, 2]
    nominal_evaluations = 1000
    baseline_run_count = (
        baseline_base_requirement_count * len(baseline_methods) * len(algorithm_seeds)
    )
    protocol = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_before_final_blind_evaluation",
        "purpose": (
            "untouched final evaluation after the previous 90-condition v7 blind set was consumed "
            "for method diagnosis"
        ),
        "training_summary": portable_path(training_summary),
        "training_summary_sha256": sha256_file(training_summary),
        "baseline_cl": baseline_cl,
        "training_configuration": training_configuration,
        "training_support": TRAINING_SUPPORT,
        "extrapolation_support": EXTRAPOLATION_SUPPORT,
        "independence_from_development_set": {
            "consumed_condition_file": portable_path(consumed_conditions_path),
            "consumed_condition_file_sha256": sha256_file(consumed_conditions_path),
            "sampling_seed_changed": int(args.sampling_seed) != 20260721,
            "exact_condition_overlap": False,
            "minimum_normalized_distance_to_consumed_conditions": separation,
            "performance_values_used_for_generation": False,
        },
        "sampling": {
            "method": SAMPLING_METHOD,
            "seed": int(args.sampling_seed),
            "condition_count": len(final_rows),
            "shared_pool_count": base_requirement_count,
            "counts_by_row_kind": _counts(final_rows, "row_kind"),
            "counts_by_regime": _counts(final_rows, "regime"),
            "paired_preference_group_count": len(
                {row["group_id"] for row in final_rows if row["row_kind"] == ROW_KIND_PREFERENCE}
            ),
            "paired_preferences_per_group": 5,
            "minimum_normalized_distance_to_135_training_grid": min(
                nearest_training_grid_distance(row) for row in final_rows
            ),
        },
        "frozen_candidate_generator": {
            **checkpoint_identity,
            "proposal_ld_weights": list(PROPOSAL_LD_WEIGHTS),
            "proposal_area_weights": [1.0 - value for value in PROPOSAL_LD_WEIGHTS],
            "rollouts_per_model_proposal_pair": 1,
            "deterministic": True,
            "random_start": False,
            "candidate_from_each_rollout": (
                "one predeclared maximum-v7-design-score design; trajectory steps are ineligible"
            ),
            "candidate_pool_reused_for_all_target_weights_of_same_base_requirement": True,
        },
        "frozen_shared_pool_selector": {
            "schema_version": SELECTOR_SCHEMA_VERSION,
            "preference_independent_preparation": [
                "deduplicate identical CST parameter vectors",
                "keep aerodynamic-finite engineering-feasible candidates",
                "if none are feasible, keep only minimum normalized-constraint-violation candidates",
                "Pareto prune while maximizing ld_quality and area_quality",
            ],
            "target_selection": "argmax w_ld*ld_quality + (1-w_ld)*area_quality",
            "quality_ranges": {"ld_quality": [0.0, 1.0], "area_quality": [0.0, 1.0]},
            "tie_break": "target-independent lexicographic candidate identity",
            "post_hoc_rollout_or_checkpoint_search": False,
            "monotonicity_claim": (
                "nondecreasing L/D quality and nonincreasing area quality over increasing L/D "
                "weight when the same prepared Pareto pool is used; strict response is not guaranteed"
            ),
        },
        "online_policy_budget": {
            "accounting_unit": "attempted XFOIL call at alpha=4deg",
            "actual_calls_must_be_reported": True,
            "early_termination_calls_are_not_replaced_or_reused": True,
            "full_final_blind": full_policy_budget,
            "traditional_baseline_group_subset": subset_policy_budget,
        },
        "pretraining_budget": {
            "policy_training_timesteps": 3 * 75000,
            "by_seed": pretraining_by_seed,
            "estimated_total_training_aero_solver_calls": total_pretraining_calls,
            "must_be_reported_separately_from_online_budget": True,
        },
        "baseline_group_subset_selection": {
            "method": "one complete five-weight group per regime by deterministic maximin",
            "performance_values_used": False,
            "groups_per_regime": int(args.baseline_groups_per_regime),
            "base_requirement_count": baseline_base_requirement_count,
            "target_condition_count": len(baseline_rows),
        },
        "traditional_baselines": {
            "methods": baseline_methods,
            "algorithm_seeds": algorithm_seeds,
            "population_size": 100,
            "generations": 10,
            "nominal_function_evaluations_per_base_requirement_run": nominal_evaluations,
            "run_once_per_base_requirement_not_once_per_target_weight": True,
            "evaluated_history_is_one_shared_candidate_pool_for_all_five_weights": True,
            "same_feasibility_pareto_and_weighted_sum_selector_as_policy": True,
            "run_count": baseline_run_count,
            "nominal_total_function_evaluations": baseline_run_count * nominal_evaluations,
            "postprocess_aero_calls_allowed": 0,
        },
        "engineering_success": {
            "aerodynamic_solution_finite": True,
            "absolute_relative_cl_error_max": 0.02,
            "area_inside_requested_interval": True,
            "q_area_49_is_primary_success": False,
        },
        "high_quality_secondary_metric": "engineering success AND q_area>=49",
        "post_blind_policy": {
            "condition_removal": False,
            "checkpoint_reselection": False,
            "selector_or_budget_retuning": False,
            "reward_or_architecture_retuning": False,
            "new_test_generation_after_observing_results": False,
        },
        "file_sha256": csv_hashes,
    }
    write_json_atomic(outputs["protocol.json"], protocol)

    print(f"Frozen final shared-pool protocol: {output_dir}")
    print(f"Final blind target conditions: {len(final_rows)}")
    print(f"Unique shared pools: {base_requirement_count}")
    print(f"Grouped traditional-baseline targets: {len(baseline_rows)}")
    print(f"Grouped traditional-baseline pools: {baseline_base_requirement_count}")
    print(f"Maximum full policy XFOIL calls: {full_policy_budget['maximum_online_aero_solver_calls']}")
    print(f"Nominal traditional-baseline XFOIL calls: {baseline_run_count * nominal_evaluations}")
    print(f"Minimum distance to consumed v7 conditions: {separation:.12f}")
    for filename, digest in csv_hashes.items():
        print(f"SHA-256 {filename}: {digest}")


if __name__ == "__main__":
    main()
