"""Freeze the v9 Markov-corrected final blind benchmark before evaluation.

The v7 and v8 condition files have already been consumed for diagnosis and
method selection.  This script creates a new condition set, verifies that it
does not duplicate either consumed set, freezes the three 300k checkpoints,
and records the policy and traditional-optimizer budgets before any final
blind aerodynamic result is observed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_v7_continuous_blind_protocol import infer_training_protocol
from scripts.generate_v8_shared_pool_final_protocol import estimate_pretraining_budget
from src.optimization.continuous_benchmark import sha256_file, write_json_atomic
from src.optimization.continuous_evaluation import resolve_checkpoint
from src.optimization.sb3_checkpoint import load_ppo_checkpoint
from src.optimization.shared_candidate_pool import (
    DEFAULT_MAX_EPISODE_STEPS,
    PROPOSAL_LD_WEIGHTS,
    SCHEMA_VERSION as SELECTOR_SCHEMA_VERSION,
)
from src.optimization.v7_continuous_benchmark import (
    generate_test_rows,
    EXTRAPOLATION_SUPPORT,
    ROW_KIND_PREFERENCE,
    TRAINING_SUPPORT,
    nearest_training_grid_distance,
    read_condition_csv,
    validate_condition_rows,
    write_condition_csv,
)
from src.optimization.v8_shared_pool_benchmark import (
    SAMPLING_METHOD,
    build_grouped_baseline_subset,
    generate_final_test_rows,
    minimum_reference_distance,
    unique_base_requirement_count,
)


SCHEMA_VERSION = "v9-markov-shared-pool-final-blind-v1"
TRAINING_SEEDS = (0, 1, 2)
CHECKPOINT_TIMESTEP = 300_000
ONLINE_BUDGET_PER_SEED_POOL = 1_000
ROLLOUTS_PER_PROPOSAL_PAIR_MAX = 24
DEFAULT_SAMPLING_SEED = 20260823
DEFAULT_ROLLOUT_SEED = 20260831


def project_path(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def counts(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, int]:
    return {
        str(value): sum(str(row[key]) == str(value) for row in rows)
        for value in sorted({str(row[key]) for row in rows})
    }


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def normalized_training_configuration(summary_path: Path) -> tuple[float, Dict[str, Any]]:
    baseline_cl, configuration = infer_training_protocol(summary_path)
    configuration = dict(configuration)
    configuration.pop("training_seed", None)
    summary = load_json(summary_path)
    if int(summary.get("total_timesteps", -1)) != CHECKPOINT_TIMESTEP:
        raise ValueError(
            f"{summary_path} has total_timesteps={summary.get('total_timesteps')!r}; "
            f"expected {CHECKPOINT_TIMESTEP}"
        )
    if int(summary.get("condition_pool_size", -1)) != 135:
        raise ValueError(f"{summary_path} does not describe the frozen 135-condition pool")
    return float(baseline_cl), configuration


def validate_training_runs(
    training_results_root: Path, models_root: Path
) -> tuple[float, Dict[str, Any], Dict[str, Any], Dict[str, str]]:
    baseline_cl: float | None = None
    shared_configuration: Dict[str, Any] | None = None
    summaries: Dict[str, Any] = {}
    checkpoint_hashes: Dict[str, str] = {}
    shared_observation_shape: tuple[int, ...] | None = None
    shared_action_shape: tuple[int, ...] | None = None
    for seed in TRAINING_SEEDS:
        summary_path = training_results_root / f"seed_{seed}" / "training_summary.json"
        current_cl, current_configuration = normalized_training_configuration(summary_path)
        summary = load_json(summary_path)
        if int(summary.get("seed", -1)) != seed:
            raise ValueError(f"Training summary seed mismatch: {summary_path}")
        if baseline_cl is None:
            baseline_cl = current_cl
            shared_configuration = current_configuration
        else:
            if not math.isclose(current_cl, baseline_cl, abs_tol=1e-12):
                raise ValueError("Training seeds do not use the same baseline lift coefficient")
            if current_configuration != shared_configuration:
                raise ValueError("Training seeds do not share an identical frozen configuration")
        checkpoint = resolve_checkpoint(models_root, seed, CHECKPOINT_TIMESTEP)
        model = load_ppo_checkpoint(checkpoint, device="cpu")
        observation_shape = tuple(int(value) for value in model.observation_space.shape)
        action_shape = tuple(int(value) for value in model.action_space.shape)
        if shared_observation_shape is None:
            shared_observation_shape = observation_shape
            shared_action_shape = action_shape
        elif (
            observation_shape != shared_observation_shape
            or action_shape != shared_action_shape
        ):
            raise ValueError("The three frozen checkpoints do not share identical spaces")
        summaries[str(seed)] = {
            "path": portable_path(summary_path),
            "sha256": sha256_file(summary_path),
            "total_timesteps": int(summary["total_timesteps"]),
            "episodes": int(summary.get("episodes", 0)),
            "minimum_samples_per_condition": int(
                summary["condition_sampling"]["minimum_samples_per_condition"]
            ),
            "maximum_samples_per_condition": int(
                summary["condition_sampling"]["maximum_samples_per_condition"]
            ),
            "checkpoint_load_verified": True,
            "observation_shape": list(observation_shape),
            "action_shape": list(action_shape),
        }
        checkpoint_hashes[str(seed)] = sha256_file(checkpoint)
    assert baseline_cl is not None and shared_configuration is not None
    return baseline_cl, shared_configuration, summaries, checkpoint_hashes


def rename_final_identifiers(rows: Sequence[Mapping[str, Any]]) -> list[Dict[str, Any]]:
    group_map = {
        str(group_id): str(group_id).replace("final_", "v9final_", 1)
        for group_id in {str(row["group_id"]) for row in rows}
    }
    output: list[Dict[str, Any]] = []
    for source in rows:
        row = dict(source)
        row["condition_id"] = str(row["condition_id"]).replace(
            "final_", "v9final_", 1
        )
        row["group_id"] = group_map[str(row["group_id"])]
        output.append(row)
    return output


def reference_files(output_dir: Path, baseline_cl: float) -> list[Path]:
    """Recreate the two earlier input designs without past experiment outputs."""
    paths = []
    for name, generator, seed in (
        ("v7", generate_test_rows, 20260721),
        ("v8", generate_final_test_rows, 20260731),
    ):
        path = output_dir / "reference_inputs" / f"{name}_conditions.csv"
        rows = generator(baseline_cl=baseline_cl, sampling_seed=seed)
        validate_condition_rows(rows, expected_split="test")
        if path.exists():
            if read_condition_csv(path) != rows:
                raise FileExistsError(f"Different reference inputs already exist at {path}")
        else:
            write_condition_csv(path, rows)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-results-root",
        default="results/reviewer_revision_v9_markov_fix",
    )
    parser.add_argument(
        "--models-root",
        default="models/reviewer_revision_v9_markov_fix",
    )
    parser.add_argument(
        "--consumed-condition-files",
        nargs="+",
        help="Use explicit previous test inputs instead of regenerating the v7/v8 designs.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/reviewer_revision_v9_markov_fix/final_blind_v9",
    )
    parser.add_argument("--sampling-seed", type=int, default=DEFAULT_SAMPLING_SEED)
    parser.add_argument("--base-rollout-seed", type=int, default=DEFAULT_ROLLOUT_SEED)
    parser.add_argument("--baseline-groups-per-regime", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    training_results_root = project_path(args.training_results_root)
    models_root = project_path(args.models_root)
    output_dir = project_path(args.output_dir)
    outputs = {
        "final_blind_conditions.csv": output_dir / "final_blind_conditions.csv",
        "baseline_group_subset.csv": output_dir / "baseline_group_subset.csv",
        "protocol.json": output_dir / "protocol.json",
    }
    protected = (
        output_dir / "policy_evaluation",
        output_dir / "traditional_baselines_shared_pool",
        output_dir / "final_report",
    )
    if any(path.exists() for path in protected):
        raise SystemExit(
            "The v9 final protocol cannot be regenerated after any final evaluation has begun"
        )
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not args.force:
        raise SystemExit(
            "Refusing to overwrite the frozen v9 final protocol:\n"
            + "\n".join(str(path) for path in existing)
        )

    (
        baseline_cl,
        training_configuration,
        training_summaries,
        checkpoint_hashes,
    ) = validate_training_runs(training_results_root, models_root)
    consumed_paths = (
        [project_path(value) for value in args.consumed_condition_files]
        if args.consumed_condition_files else reference_files(output_dir, baseline_cl)
    )

    final_rows = rename_final_identifiers(
        generate_final_test_rows(
            baseline_cl=baseline_cl,
            sampling_seed=int(args.sampling_seed),
        )
    )
    validate_condition_rows(final_rows, expected_split="test")
    reference_records: list[Dict[str, Any]] = []
    combined_reference_rows: list[Dict[str, Any]] = []
    for consumed_path in consumed_paths:
        reference_rows = read_condition_csv(consumed_path)
        validate_condition_rows(reference_rows, expected_split="test")
        distance = minimum_reference_distance(final_rows, reference_rows)
        if not math.isfinite(distance) or distance <= 1e-10:
            raise ValueError(f"Final conditions duplicate a consumed set: {consumed_path}")
        combined_reference_rows.extend(reference_rows)
        reference_records.append(
            {
                "path": portable_path(consumed_path),
                "sha256": sha256_file(consumed_path),
                "minimum_normalized_distance": distance,
                "exact_condition_overlap": False,
            }
        )
    combined_distance = minimum_reference_distance(final_rows, combined_reference_rows)

    baseline_rows = build_grouped_baseline_subset(
        final_rows,
        groups_per_regime=int(args.baseline_groups_per_regime),
    )
    validate_condition_rows(baseline_rows, expected_split="baseline_subset")
    pool_count = unique_base_requirement_count(final_rows)
    baseline_pool_count = unique_base_requirement_count(baseline_rows)
    if pool_count != 54:
        raise ValueError(f"Expected 54 final shared pools, found {pool_count}")
    if baseline_pool_count != 3 * int(args.baseline_groups_per_regime):
        raise ValueError("Unexpected number of baseline shared pools")

    pretraining_by_seed: Dict[str, Any] = {}
    for seed in TRAINING_SEEDS:
        history_path = training_results_root / f"seed_{seed}" / "training_history.json"
        pretraining_by_seed[str(seed)] = estimate_pretraining_budget(
            history_path, CHECKPOINT_TIMESTEP
        )
    total_pretraining_calls = sum(
        int(item["estimated_training_aero_solver_calls"])
        for item in pretraining_by_seed.values()
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_condition_csv(outputs["final_blind_conditions.csv"], final_rows)
    write_condition_csv(outputs["baseline_group_subset.csv"], baseline_rows)
    csv_hashes = {
        name: sha256_file(path)
        for name, path in outputs.items()
        if name.endswith(".csv")
    }

    baseline_methods = ["nsga2", "moead"]
    algorithm_seeds = [0, 1, 2]
    baseline_evaluations = 1_000
    baseline_run_count = (
        baseline_pool_count * len(baseline_methods) * len(algorithm_seeds)
    )
    protocol = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_before_final_blind_evaluation",
        "purpose": (
            "untouched final evaluation of the frozen v9 Markov-corrected 300k "
            "FiLM-PPO method after v7 and v8 conditions were consumed for development"
        ),
        "baseline_cl": baseline_cl,
        "training_configuration": training_configuration,
        "training_support": TRAINING_SUPPORT,
        "extrapolation_support": EXTRAPOLATION_SUPPORT,
        "training_runs": {
            "seeds": list(TRAINING_SEEDS),
            "checkpoint_timestep": CHECKPOINT_TIMESTEP,
            "summaries": training_summaries,
            "checkpoint_sha256": checkpoint_hashes,
            "candidate_pools_are_separate_by_training_seed": True,
        },
        "independence_from_consumed_sets": {
            "references": reference_records,
            "minimum_normalized_distance_to_any_consumed_condition": combined_distance,
            "sampling_seed_changed": int(args.sampling_seed) not in {20260721, 20260731},
            "performance_values_used_for_generation": False,
        },
        "sampling": {
            "method": SAMPLING_METHOD,
            "seed": int(args.sampling_seed),
            "condition_count": len(final_rows),
            "shared_pool_count": pool_count,
            "counts_by_row_kind": counts(final_rows, "row_kind"),
            "counts_by_regime": counts(final_rows, "regime"),
            "paired_preference_group_count": len(
                {
                    row["group_id"]
                    for row in final_rows
                    if row["row_kind"] == ROW_KIND_PREFERENCE
                }
            ),
            "paired_preferences_per_group": 5,
            "minimum_normalized_distance_to_135_training_grid": min(
                nearest_training_grid_distance(row) for row in final_rows
            ),
        },
        "frozen_candidate_generator": {
            "training_seeds": list(TRAINING_SEEDS),
            "checkpoint_timestep": CHECKPOINT_TIMESTEP,
            "checkpoint_sha256": checkpoint_hashes,
            "proposal_ld_weights": list(PROPOSAL_LD_WEIGHTS),
            "proposal_area_weights": [1.0 - value for value in PROPOSAL_LD_WEIGHTS],
            "rollouts_per_proposal_pair_max": ROLLOUTS_PER_PROPOSAL_PAIR_MAX,
            "deterministic": False,
            "random_start": False,
            "base_rollout_seed": int(args.base_rollout_seed),
            "schedule": "training seed -> shared pool -> replicate -> proposal weight",
            "candidate_from_each_rollout": (
                "one predeclared best-selection design from one stochastic rollout; "
                "trajectory states are ineligible"
            ),
            "candidate_pool_reused_for_all_target_weights_of_same_base_requirement": True,
            "candidate_pool_reused_across_training_seeds": False,
            "final_rollout_is_predeclared_to_truncate_at_remaining_call_budget": True,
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
                "nondecreasing L/D quality and nonincreasing area quality over increasing "
                "L/D weight for the same prepared Pareto pool"
            ),
        },
        "online_policy_budget": {
            "accounting_unit": "attempted XFOIL call at alpha=4deg",
            "primary_budget_per_training_seed_per_shared_pool": ONLINE_BUDGET_PER_SEED_POOL,
            "maximum_episode_steps": DEFAULT_MAX_EPISODE_STEPS,
            "actual_calls_must_be_reported": True,
            "budget_overshoot_allowed": False,
            "full_final_blind": {
                "training_seed_count": len(TRAINING_SEEDS),
                "shared_pool_count_per_seed": pool_count,
                "maximum_candidate_calls_per_seed": (
                    pool_count * ONLINE_BUDGET_PER_SEED_POOL
                ),
                "maximum_candidate_calls_all_seeds": (
                    len(TRAINING_SEEDS)
                    * pool_count
                    * ONLINE_BUDGET_PER_SEED_POOL
                ),
                "environment_initialization_calls_reported_separately": True,
            },
            "traditional_baseline_group_subset": {
                "training_seed_count": len(TRAINING_SEEDS),
                "shared_pool_count_per_seed": baseline_pool_count,
                "maximum_candidate_calls_per_seed": (
                    baseline_pool_count * ONLINE_BUDGET_PER_SEED_POOL
                ),
                "maximum_candidate_calls_all_seeds": (
                    len(TRAINING_SEEDS)
                    * baseline_pool_count
                    * ONLINE_BUDGET_PER_SEED_POOL
                ),
            },
        },
        "pretraining_budget": {
            "policy_training_timesteps": len(TRAINING_SEEDS) * CHECKPOINT_TIMESTEP,
            "by_seed": pretraining_by_seed,
            "estimated_total_training_aero_solver_calls": total_pretraining_calls,
            "must_be_reported_separately_from_online_budget": True,
        },
        "baseline_group_subset_selection": {
            "method": "one complete five-weight group per regime by deterministic maximin",
            "performance_values_used": False,
            "groups_per_regime": int(args.baseline_groups_per_regime),
            "base_requirement_count": baseline_pool_count,
            "target_condition_count": len(baseline_rows),
        },
        "traditional_baselines": {
            "methods": baseline_methods,
            "algorithm_seeds": algorithm_seeds,
            "population_size": 100,
            "generations": 10,
            "nominal_function_evaluations_per_base_requirement_run": baseline_evaluations,
            "run_once_per_base_requirement_not_once_per_target_weight": True,
            "evaluated_history_is_one_shared_candidate_pool_for_all_five_weights": True,
            "same_feasibility_pareto_and_weighted_sum_selector_as_policy": True,
            "run_count": baseline_run_count,
            "nominal_total_function_evaluations": baseline_run_count
            * baseline_evaluations,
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

    print(f"Frozen v9 final blind protocol: {output_dir}")
    print(f"Final target conditions: {len(final_rows)}")
    print(f"Shared pools per policy seed: {pool_count}")
    print(f"Baseline target conditions: {len(baseline_rows)}")
    print(f"Baseline shared pools: {baseline_pool_count}")
    print(
        "Maximum policy candidate calls across all seeds: "
        f"{len(TRAINING_SEEDS) * pool_count * ONLINE_BUDGET_PER_SEED_POOL}"
    )
    print(
        "Nominal traditional-baseline calls: "
        f"{baseline_run_count * baseline_evaluations}"
    )
    print(
        "Minimum normalized distance to any consumed condition: "
        f"{combined_distance:.12f}"
    )
    for filename, digest in csv_hashes.items():
        print(f"SHA-256 {filename}: {digest}")


if __name__ == "__main__":
    main()
