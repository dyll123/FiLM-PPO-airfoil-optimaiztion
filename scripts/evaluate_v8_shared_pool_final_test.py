"""Evaluate the frozen v8 final set with one shared candidate pool per requirement."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Iterable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import evaluate_v2_pilot_grid as common
from src.optimization.continuous_benchmark import json_safe, sha256_file, write_json_atomic
from src.optimization.continuous_evaluation import resolve_checkpoint
from src.optimization.multi_objective_env import EpisodeCondition
from src.optimization.sb3_checkpoint import load_ppo_checkpoint
from src.optimization.shared_candidate_pool import (
    PROPOSAL_LD_WEIGHTS,
    SCHEMA_VERSION as SELECTOR_SCHEMA_VERSION,
    monotonicity_report,
    select_for_weights,
)
from src.optimization.v7_continuous_benchmark import (
    ROW_KIND_PREFERENCE,
    read_condition_csv,
    validate_condition_rows,
)
from src.optimization.v8_shared_pool_benchmark import (
    SCHEMA_VERSION,
    base_requirement_key,
    unique_base_requirement_count,
)
from train_rl import evaluate_policy_once, make_env


def project_path(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(json_safe(row), ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


def read_jsonl(path: Path) -> list[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid progress file at {path}:{line_number}") from exc
    return rows


def write_rows_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if not fields:
        fields = ["condition_id"]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for source in rows:
            row = dict(source)
            for key, value in row.items():
                if isinstance(value, (list, tuple, dict)):
                    row[key] = json.dumps(json_safe(value), ensure_ascii=False)
            writer.writerow(row)
    temporary.replace(path)


def load_protocol(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        protocol = json.load(handle)
    if protocol.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported final protocol: {protocol.get('schema_version')!r}")
    if protocol.get("status") != "frozen_before_final_blind_evaluation":
        raise ValueError("The final protocol is not in its frozen pre-evaluation state")
    selector = protocol.get("frozen_shared_pool_selector") or {}
    if selector.get("schema_version") != SELECTOR_SCHEMA_VERSION:
        raise ValueError("Shared-candidate selector schema does not match the frozen protocol")
    for filename, expected in (protocol.get("file_sha256") or {}).items():
        candidate = path.parent / filename
        actual = sha256_file(candidate)
        if actual != expected:
            raise RuntimeError(
                f"Frozen final-test file changed: {candidate}\nexpected {expected}\nactual   {actual}"
            )
    return protocol


def pool_id_for_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    group_ids = {str(row["group_id"]) for row in rows}
    if len(group_ids) != 1:
        raise ValueError(f"One physical requirement maps to multiple groups: {group_ids}")
    return next(iter(group_ids))


def group_conditions(
    conditions: Sequence[Mapping[str, Any]],
) -> list[tuple[str, list[Mapping[str, Any]]]]:
    grouped: dict[tuple[float, float], list[Mapping[str, Any]]] = {}
    for condition in conditions:
        grouped.setdefault(base_requirement_key(condition), []).append(condition)
    output = []
    for key in sorted(grouped):
        members = sorted(grouped[key], key=lambda row: float(row["ld_weight"]))
        output.append((pool_id_for_rows(members), members))
    return output


def proposal_condition(
    representative: Mapping[str, Any], proposal_ld_weight: float, pool_id: str
) -> EpisodeCondition:
    return EpisodeCondition(
        target_cl=float(representative["target_cl"]),
        ld_ratio=float(proposal_ld_weight),
        area=float(1.0 - proposal_ld_weight),
        area_min_ratio=float(representative["area_min_ratio"]),
        area_max_ratio=float(representative["area_max_ratio"]),
        name=f"{pool_id}_proposal_w{proposal_ld_weight:.2f}",
    )


def candidate_row(
    *,
    result: Mapping[str, Any],
    representative: Mapping[str, Any],
    pool_id: str,
    proposal_ld_weight: float,
    seed: int,
    timestep: int,
    checkpoint: Path,
    solver_calls: int,
    initialization_calls: int,
) -> Dict[str, Any]:
    condition = proposal_condition(representative, proposal_ld_weight, pool_id)
    row = common.result_row(
        result=result,
        condition_id=f"{pool_id}_seed{seed}_proposal{proposal_ld_weight:.2f}",
        condition=condition,
        seed=seed,
        timestep=timestep,
        checkpoint=checkpoint,
        solver_calls=solver_calls,
        initialization_calls=initialization_calls,
    )
    design = common.select_predeclared_design(result)
    target_error = common.finite_float(design.get("area_target_error_normalized"))
    row.update(
        {
            "candidate_id": row["condition_id"],
            "pool_id": pool_id,
            "source_ld_weight": float(proposal_ld_weight),
            "source_area_weight": float(1.0 - proposal_ld_weight),
            "cl_scale": float(representative["cl_scale"]),
            "area_target_ratio": float(representative["area_target_ratio"]),
            "area_half_width_ratio": float(representative["area_half_width_ratio"]),
            "regime": representative["regime"],
            "extrapolated_variables": representative.get("extrapolated_variables", ""),
            "area_target": common.finite_float(design.get("area_target")),
            "area_target_error_normalized": target_error,
            "abs_area_target_error_normalized": (
                abs(target_error) if math.isfinite(target_error) else float("nan")
            ),
            "ld_quality": common.finite_float(design.get("ld_quality")),
            "area_quality": common.finite_float(design.get("area_quality")),
            "params": design.get("params") or [],
            "candidate_selection_rule": "maximum_v7_design_score_in_one_deterministic_rollout",
        }
    )
    return row


def candidate_error_row(
    *,
    representative: Mapping[str, Any],
    pool_id: str,
    proposal_ld_weight: float,
    seed: int,
    timestep: int,
    checkpoint: Path,
    solver_calls: int,
    initialization_calls: int,
    exc: Exception,
) -> Dict[str, Any]:
    condition = proposal_condition(representative, proposal_ld_weight, pool_id)
    row = common.error_row(
        condition_id=f"{pool_id}_seed{seed}_proposal{proposal_ld_weight:.2f}",
        condition=condition,
        seed=seed,
        timestep=timestep,
        checkpoint=checkpoint,
        solver_calls=solver_calls,
        initialization_calls=initialization_calls,
        exc=exc,
    )
    row.update(
        {
            "candidate_id": row["condition_id"],
            "pool_id": pool_id,
            "source_ld_weight": float(proposal_ld_weight),
            "source_area_weight": float(1.0 - proposal_ld_weight),
            "cl_scale": float(representative["cl_scale"]),
            "area_target_ratio": float(representative["area_target_ratio"]),
            "area_half_width_ratio": float(representative["area_half_width_ratio"]),
            "regime": representative["regime"],
            "extrapolated_variables": representative.get("extrapolated_variables", ""),
            "ld_quality": float("nan"),
            "area_quality": float("nan"),
            "area_target_error_normalized": float("nan"),
            "params": [],
        }
    )
    return row


def selected_output_row(
    condition: Mapping[str, Any], selection: Mapping[str, Any]
) -> Dict[str, Any]:
    row = dict(selection)
    row.update(
        {
            "condition_id": str(condition["condition_id"]),
            "group_id": str(condition["group_id"]),
            "row_kind": str(condition["row_kind"]),
            "split": str(condition["split"]),
            "regime": str(condition["regime"]),
            "extrapolated_variables": condition.get("extrapolated_variables", ""),
            "weight_rank": condition.get("weight_rank", ""),
            "cl_scale": float(condition["cl_scale"]),
            "target_cl": float(condition["target_cl"]),
            "ld_weight": float(condition["ld_weight"]),
            "area_weight": float(condition["area_weight"]),
            "area_target_ratio": float(condition["area_target_ratio"]),
            "area_min_ratio": float(condition["area_min_ratio"]),
            "area_max_ratio": float(condition["area_max_ratio"]),
            "source_training_seed": int(selection["training_seed"]),
            "source_proposal_ld_weight": float(selection["source_ld_weight"]),
            "source_candidate_id": str(selection["candidate_id"]),
            "selection_rule": "frozen_shared_pool_normalized_weighted_sum",
        }
    )
    row["high_quality_qarea49"] = bool(
        row.get("engineering_feasible", False)
        and math.isfinite(common.finite_float(row.get("q_area")))
        and common.finite_float(row.get("q_area")) >= 49.0
    )
    row["design_score"] = common.finite_float(row.get("shared_pool_selection_score"))
    return row


def failed_output_row(
    condition: Mapping[str, Any], pool_id: str, exc: Exception
) -> Dict[str, Any]:
    return {
        "condition_id": str(condition["condition_id"]),
        "group_id": str(condition["group_id"]),
        "pool_id": pool_id,
        "row_kind": str(condition["row_kind"]),
        "split": str(condition["split"]),
        "regime": str(condition["regime"]),
        "extrapolated_variables": condition.get("extrapolated_variables", ""),
        "weight_rank": condition.get("weight_rank", ""),
        "cl_scale": float(condition["cl_scale"]),
        "target_cl": float(condition["target_cl"]),
        "ld_weight": float(condition["ld_weight"]),
        "area_weight": float(condition["area_weight"]),
        "area_target_ratio": float(condition["area_target_ratio"]),
        "aero_valid": False,
        "cl_feasible": False,
        "area_feasible": False,
        "engineering_feasible": False,
        "high_quality_qarea49": False,
        "selection_rule": "shared_pool_selection_failure_recorded_in_denominator",
        "evaluation_error": f"{type(exc).__name__}: {exc}",
    }


def summarize_outputs(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    base = common.summarize_group(rows)
    base["n_selected_outputs"] = base.pop("n_rollouts")
    return base


def grouped_output_summary(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, Any]:
    return {
        str(value): summarize_outputs([row for row in rows if str(row.get(key)) == str(value)])
        for value in sorted({str(row.get(key)) for row in rows})
    }


def finite_mean(values: Iterable[Any]) -> float | None:
    finite = [value for item in values if math.isfinite(value := common.finite_float(item))]
    return mean(finite) if finite else None


def build_manifest(
    *,
    protocol_path: Path,
    conditions_path: Path,
    models_root: Path,
    seeds: Sequence[int],
    checkpoint_step: int,
    frozen_hashes: Mapping[str, str],
) -> Dict[str, Any]:
    checkpoints = {
        int(seed): resolve_checkpoint(models_root, int(seed), int(checkpoint_step)) for seed in seeds
    }
    actual_hashes = {str(seed): sha256_file(path) for seed, path in checkpoints.items()}
    if actual_hashes != {str(key): str(value) for key, value in frozen_hashes.items()}:
        raise RuntimeError(
            "Checkpoint hashes do not match the models frozen before final-test generation"
        )
    return {
        "protocol_path": portable_path(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "conditions_path": portable_path(conditions_path),
        "conditions_sha256": sha256_file(conditions_path),
        "training_seeds": [int(seed) for seed in seeds],
        "checkpoint_timestep": int(checkpoint_step),
        "checkpoint_paths": {str(seed): portable_path(path) for seed, path in checkpoints.items()},
        "checkpoint_sha256": actual_hashes,
        "proposal_ld_weights": list(PROPOSAL_LD_WEIGHTS),
        "selector_schema_version": SELECTOR_SCHEMA_VERSION,
        "rollout_candidate_rule": "one maximum-v7-design-score design per deterministic rollout",
        "intermediate_trajectory_candidates_eligible": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="results/reviewer_revision_v8_shared_pool_final/final_blind/protocol.json",
    )
    parser.add_argument(
        "--conditions",
        default=(
            "results/reviewer_revision_v8_shared_pool_final/final_blind/"
            "final_blind_conditions.csv"
        ),
    )
    parser.add_argument("--models-root", default="models/reviewer_revision_v7_additive_constraint_pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--checkpoint-step", type=int, default=75000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    protocol_path = project_path(args.protocol)
    conditions_path = project_path(args.conditions)
    models_root = project_path(args.models_root)
    protocol = load_protocol(protocol_path)
    expected_conditions = (protocol_path.parent / "final_blind_conditions.csv").resolve()
    if conditions_path != expected_conditions:
        raise ValueError(f"Final evaluation must use the frozen file: {expected_conditions}")
    conditions = read_condition_csv(conditions_path)
    validate_condition_rows(conditions, expected_split="test")
    pools = group_conditions(conditions)
    if len(pools) != unique_base_requirement_count(conditions):
        raise RuntimeError("Shared-pool grouping is inconsistent")

    generator = protocol["frozen_candidate_generator"]
    frozen_seeds = [int(seed) for seed in generator["training_seeds"]]
    if sorted(args.seeds) != sorted(frozen_seeds):
        raise ValueError("All three frozen candidate-generator seeds must be used")
    if int(args.checkpoint_step) != int(generator["checkpoint_timestep"]):
        raise ValueError("The final protocol fixes the checkpoint at 75k")
    if tuple(float(value) for value in generator["proposal_ld_weights"]) != PROPOSAL_LD_WEIGHTS:
        raise ValueError("Proposal weights differ from the frozen selector implementation")

    output_dir = protocol_path.parent / "policy_evaluation_shared_pool"
    manifest_path = output_dir / "evaluation_manifest.json"
    progress_path = output_dir / "candidate_progress.jsonl"
    candidates_path = output_dir / "candidate_rollouts.csv"
    selected_path = output_dir / "selected_outputs.csv"
    pools_path = output_dir / "pool_summary.csv"
    preference_path = output_dir / "preference_groups.csv"
    failures_path = output_dir / "selected_failures.csv"
    summary_path = output_dir / "blind_summary.json"
    outputs = (
        manifest_path,
        progress_path,
        candidates_path,
        selected_path,
        pools_path,
        preference_path,
        failures_path,
        summary_path,
    )
    if summary_path.exists():
        raise SystemExit("The completed final blind evaluation is immutable")
    if progress_path.exists() and not args.resume:
        raise SystemExit("Candidate progress already exists. Continue with --resume")
    if any(path.exists() for path in outputs) and not args.resume:
        raise SystemExit("Final blind outputs already exist. Use --resume")
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(
        protocol_path=protocol_path,
        conditions_path=conditions_path,
        models_root=models_root,
        seeds=args.seeds,
        checkpoint_step=args.checkpoint_step,
        frozen_hashes=generator["checkpoint_sha256"],
    )
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            if json.load(handle) != manifest:
                raise RuntimeError("Final protocol, models, or selector changed after evaluation began")
    else:
        write_json_atomic(manifest_path, manifest)

    candidate_rows = read_jsonl(progress_path) if args.resume else []
    completed = {
        (
            str(row["pool_id"]),
            int(row["training_seed"]),
            round(float(row["source_ld_weight"]), 12),
        )
        for row in candidate_rows
    }
    expected = {
        (pool_id, int(seed), round(float(weight), 12))
        for pool_id, _ in pools
        for seed in args.seeds
        for weight in PROPOSAL_LD_WEIGHTS
    }
    if completed - expected:
        raise RuntimeError("Candidate progress contains a rollout outside the frozen protocol")

    configuration = protocol["training_configuration"]
    pool_lookup = {pool_id: members for pool_id, members in pools}
    for seed in sorted(args.seeds):
        pending = [item for item in expected if item[1] == seed and item not in completed]
        if not pending:
            print(f"Seed {seed}: all shared-pool proposals already complete")
            continue
        checkpoint = resolve_checkpoint(models_root, int(seed), int(args.checkpoint_step))
        model = load_ppo_checkpoint(checkpoint, device=args.device)
        first_pool_id = sorted(pool_lookup)[0]
        first_condition = proposal_condition(
            pool_lookup[first_pool_id][0], PROPOSAL_LD_WEIGHTS[0], first_pool_id
        )
        env = make_env(
            condition_pool=[first_condition],
            sample_condition_on_reset=False,
            training=False,
            reward_mode=str(configuration["reward_mode"]),
            design_score_quality_floor=float(configuration["design_score_quality_floor"]),
            cl_gate_power=float(configuration["cl_gate_power"]),
            constraint_combination=str(configuration["constraint_combination"]),
            cl_violation_penalty=float(configuration["cl_violation_penalty"]),
            area_violation_penalty=float(configuration["area_violation_penalty"]),
        )
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError("Checkpoint and environment observation spaces do not match")
        initialization_calls = int(env.aero_solver_call_count)
        seed_index = 0
        seed_total = len(pending)
        for pool_id in sorted(pool_lookup):
            representative = pool_lookup[pool_id][0]
            for proposal_weight in PROPOSAL_LD_WEIGHTS:
                key = (pool_id, int(seed), round(float(proposal_weight), 12))
                if key in completed:
                    continue
                seed_index += 1
                condition = proposal_condition(representative, proposal_weight, pool_id)
                calls_before = int(env.aero_solver_call_count)
                try:
                    result = evaluate_policy_once(
                        model,
                        env,
                        deterministic=True,
                        reset_options={"condition": asdict(condition), "random_start": False},
                    )
                    row = candidate_row(
                        result=result,
                        representative=representative,
                        pool_id=pool_id,
                        proposal_ld_weight=proposal_weight,
                        seed=int(seed),
                        timestep=int(args.checkpoint_step),
                        checkpoint=checkpoint,
                        solver_calls=int(env.aero_solver_call_count) - calls_before,
                        initialization_calls=initialization_calls if seed_index == 1 else 0,
                    )
                except Exception as exc:
                    row = candidate_error_row(
                        representative=representative,
                        pool_id=pool_id,
                        proposal_ld_weight=proposal_weight,
                        seed=int(seed),
                        timestep=int(args.checkpoint_step),
                        checkpoint=checkpoint,
                        solver_calls=int(env.aero_solver_call_count) - calls_before,
                        initialization_calls=initialization_calls if seed_index == 1 else 0,
                        exc=exc,
                    )
                    print(f"  ERROR {row['candidate_id']}: {row['evaluation_error']}")
                append_jsonl(progress_path, row)
                candidate_rows.append(row)
                completed.add(key)
                print(
                    f"  seed={seed} {seed_index:03d}/{seed_total} {pool_id} "
                    f"proposal={proposal_weight:.2f} feasible={row.get('engineering_feasible', False)}"
                )

    missing = expected - completed
    if missing:
        raise RuntimeError(f"Final candidate generation is incomplete: {len(missing)} remain")
    candidate_rows = sorted(
        candidate_rows,
        key=lambda row: (
            str(row["pool_id"]),
            int(row["training_seed"]),
            float(row["source_ld_weight"]),
        ),
    )
    write_rows_csv(candidates_path, candidate_rows)

    selected_rows: list[Dict[str, Any]] = []
    pool_summaries: list[Dict[str, Any]] = []
    preference_summaries: list[Dict[str, Any]] = []
    for pool_id, members in pools:
        candidates = [row for row in candidate_rows if row["pool_id"] == pool_id]
        target_weights = [float(row["ld_weight"]) for row in members]
        try:
            result = select_for_weights(candidates, target_weights)
            prepared = result["prepared_pool"]
            outputs_for_pool = [
                selected_output_row(condition, selection)
                for condition, selection in zip(members, result["selections"])
            ]
            selected_rows.extend(outputs_for_pool)
            monotonic = monotonicity_report(result["selections"])
            pool_summaries.append(
                {
                    "pool_id": pool_id,
                    "regime": members[0]["regime"],
                    "row_kind": members[0]["row_kind"],
                    "target_count": len(members),
                    "raw_candidate_count": prepared["raw_candidate_count"],
                    "unique_candidate_count": prepared["unique_candidate_count"],
                    "finite_aero_candidate_count": prepared["finite_aero_candidate_count"],
                    "engineering_feasible_candidate_count": prepared[
                        "engineering_feasible_candidate_count"
                    ],
                    "pareto_candidate_count": len(prepared["pareto_candidates"]),
                    "eligibility_rule_used": prepared["eligibility_rule_used"],
                    **monotonic,
                }
            )
            if members[0]["row_kind"] == ROW_KIND_PREFERENCE:
                preference_summaries.append(
                    {
                        "group_id": pool_id,
                        "regime": members[0]["regime"],
                        "extrapolated_variables": members[0].get("extrapolated_variables", ""),
                        **monotonic,
                    }
                )
        except Exception as exc:
            selected_rows.extend(failed_output_row(row, pool_id, exc) for row in members)
            pool_summaries.append(
                {
                    "pool_id": pool_id,
                    "regime": members[0]["regime"],
                    "row_kind": members[0]["row_kind"],
                    "target_count": len(members),
                    "selection_error": f"{type(exc).__name__}: {exc}",
                    "both_monotonic": False,
                }
            )

    selected_rows = sorted(selected_rows, key=lambda row: str(row["condition_id"]))
    failures = [row for row in selected_rows if not bool(row.get("engineering_feasible", False))]
    write_rows_csv(selected_path, selected_rows)
    write_rows_csv(pools_path, pool_summaries)
    write_rows_csv(preference_path, preference_summaries)
    write_rows_csv(failures_path, failures)

    actual_solver_calls = sum(int(row.get("aero_solver_calls") or 0) for row in candidate_rows)
    actual_initialization_calls = sum(
        int(row.get("environment_initialization_aero_calls") or 0) for row in candidate_rows
    )
    actual_total_calls = actual_solver_calls + actual_initialization_calls
    frozen_budget = protocol["online_policy_budget"]["full_final_blind"]
    scheduled_initialization_calls = int(
        frozen_budget["environment_initialization_aero_calls"]
    )
    recovery_initialization_calls = max(
        0, actual_initialization_calls - scheduled_initialization_calls
    )
    scheduled_calls_used = actual_solver_calls + min(
        actual_initialization_calls, scheduled_initialization_calls
    )
    if scheduled_calls_used > int(frozen_budget["maximum_online_aero_solver_calls"]):
        raise RuntimeError("Scheduled XFOIL calls exceed the frozen worst-case budget")

    preference_by_regime = {
        regime: {
            "group_count": len(group_rows),
            "both_monotonic_rate": mean(
                bool(row["both_monotonic"]) for row in group_rows
            ) if group_rows else None,
            "ld_strict_endpoint_response_rate": mean(
                bool(row["ld_strict_endpoint_response"]) for row in group_rows
            ) if group_rows else None,
            "area_strict_endpoint_response_rate": mean(
                bool(row["area_strict_endpoint_response"]) for row in group_rows
            ) if group_rows else None,
            "mean_distinct_selected_candidates": finite_mean(
                row["distinct_selected_candidates"] for row in group_rows
            ),
        }
        for regime in sorted({str(row["regime"]) for row in preference_summaries})
        for group_rows in [[row for row in preference_summaries if row["regime"] == regime]]
    }
    report = {
        "schema_version": protocol["schema_version"],
        "purpose": "untouched final shared-candidate-pool blind evaluation",
        "protocol_path": portable_path(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "manifest_path": portable_path(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "overall_selected_outputs": summarize_outputs(selected_rows),
        "by_regime": grouped_output_summary(selected_rows, "regime"),
        "by_row_kind": grouped_output_summary(selected_rows, "row_kind"),
        "shared_pool_count": len(pool_summaries),
        "candidate_rollout_count": len(candidate_rows),
        "candidate_generation_failures": sum(
            bool(row.get("evaluation_error")) for row in candidate_rows
        ),
        "selected_failure_count": len(failures),
        "preference_group_count": len(preference_summaries),
        "preference_both_monotonic_rate": mean(
            bool(row["both_monotonic"]) for row in preference_summaries
        ) if preference_summaries else None,
        "preference_ld_strict_endpoint_response_rate": mean(
            bool(row["ld_strict_endpoint_response"]) for row in preference_summaries
        ) if preference_summaries else None,
        "preference_area_strict_endpoint_response_rate": mean(
            bool(row["area_strict_endpoint_response"]) for row in preference_summaries
        ) if preference_summaries else None,
        "preference_mean_distinct_selected_candidates": finite_mean(
            row["distinct_selected_candidates"] for row in preference_summaries
        ),
        "preference_by_regime": preference_by_regime,
        "online_aero_budget": {
            "candidate_rollout_solver_calls": actual_solver_calls,
            "environment_initialization_aero_calls": actual_initialization_calls,
            "resume_recovery_initialization_aero_calls": recovery_initialization_calls,
            "scheduled_calls_used": scheduled_calls_used,
            "actual_total_aero_solver_calls": actual_total_calls,
            "frozen_maximum_aero_solver_calls": int(
                frozen_budget["maximum_online_aero_solver_calls"]
            ),
            "budget_fraction_used": actual_total_calls
            / int(frozen_budget["maximum_online_aero_solver_calls"]),
        },
        "output_files": {
            path.name: {"path": portable_path(path), "sha256": sha256_file(path)}
            for path in (
                progress_path,
                candidates_path,
                selected_path,
                pools_path,
                preference_path,
                failures_path,
            )
        },
    }
    write_json_atomic(summary_path, report)
    print(f"\nFinal shared-pool blind test complete: {summary_path}")
    print(
        "Engineering feasibility: "
        f"{report['overall_selected_outputs']['engineering_feasible_rate']:.3f}"
    )
    print(f"Actual XFOIL calls: {actual_total_calls}")


if __name__ == "__main__":
    main()
