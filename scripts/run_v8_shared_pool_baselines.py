"""Run frozen shared-pool NSGA-II and MOEA/D baselines on three requirement groups."""

from __future__ import annotations

import argparse
from importlib.metadata import version as package_version
import csv
import gzip
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_traditional_baselines import run_moead, run_nsga2
from src.optimization.continuous_benchmark import json_safe, sha256_file, write_json_atomic
from src.optimization.shared_candidate_pool import monotonicity_report, select_for_weights
from src.optimization.v7_continuous_benchmark import read_condition_csv, validate_condition_rows
from src.optimization.v8_shared_pool_benchmark import (
    SCHEMA_VERSION as V8_PROTOCOL_SCHEMA_VERSION,
    base_requirement_key,
)
from src.optimization.multi_objective_env import EpisodeCondition
from train_rl import make_env


NSGA2_PARAMETERS = {
    "objective_space": "normalized_ld_quality_and_area_quality",
    "sampling": "FloatRandomSampling",
    "crossover": "SBX",
    "crossover_probability": 0.9,
    "crossover_eta": 15.0,
    "mutation": "PM",
    "mutation_probability": "1 / 14 CST parameters",
    "mutation_eta": 20.0,
    "eliminate_duplicates": True,
}
MOEAD_PARAMETERS = {
    "objective_space": "normalized_ld_quality_and_area_quality",
    "reference_directions": "das-dennis",
    "reference_direction_partitions": 99,
    "n_neighbors": 15,
    "prob_neighbor_mating": 0.7,
    "constraint_handling": "objective_penalty_1e3",
}
V9_PROTOCOL_SCHEMA_VERSION = "v9-markov-shared-pool-final-blind-v1"


def artifact_schema(protocol_schema: str, artifact: str) -> str:
    if protocol_schema == V9_PROTOCOL_SCHEMA_VERSION:
        return f"v9-final-shared-pool-{artifact}-v1"
    return f"v8-shared-pool-{artifact}-v1"


def project_path(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def finite(value: Any, default: float = float("nan")) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def truth(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def write_gzip_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, ensure_ascii=False, allow_nan=False)
    os.replace(temporary, path)


def read_gzip_json(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def write_rows_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if not fields:
        fields = ["pool_id"]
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
    if protocol.get("schema_version") not in {
        V8_PROTOCOL_SCHEMA_VERSION,
        V9_PROTOCOL_SCHEMA_VERSION,
    }:
        raise ValueError(f"Unsupported final protocol: {protocol.get('schema_version')!r}")
    for filename, expected in (protocol.get("file_sha256") or {}).items():
        candidate = path.parent / filename
        if sha256_file(candidate) != expected:
            raise RuntimeError(f"Frozen protocol file was modified: {candidate}")
    return protocol


def grouped_conditions(
    rows: Sequence[Mapping[str, Any]],
) -> list[tuple[str, list[Mapping[str, Any]]]]:
    grouped: dict[tuple[float, float], list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(base_requirement_key(row), []).append(row)
    output = []
    for key in sorted(grouped):
        members = sorted(grouped[key], key=lambda row: float(row["ld_weight"]))
        group_ids = {str(row["group_id"]) for row in members}
        if len(group_ids) != 1 or len(members) != 5:
            raise ValueError("Every traditional-baseline pool must be one complete five-weight group")
        output.append((next(iter(group_ids)), members))
    return output


def neutral_condition(representative: Mapping[str, Any], pool_id: str) -> EpisodeCondition:
    return EpisodeCondition(
        target_cl=float(representative["target_cl"]),
        ld_ratio=0.5,
        area=0.5,
        area_min_ratio=float(representative["area_min_ratio"]),
        area_max_ratio=float(representative["area_max_ratio"]),
        name=f"{pool_id}_multiobjective_baseline",
    )


def engineering_feasible(record: Mapping[str, Any]) -> bool:
    ld = finite(record.get("ld_mean"))
    cl_error = finite(record.get("cl_error_rel"))
    area = finite(record.get("area"))
    area_min = finite(record.get("area_min"))
    area_max = finite(record.get("area_max"))
    return bool(
        truth(record.get("aero_valid", math.isfinite(ld)))
        and math.isfinite(ld)
        and math.isfinite(cl_error)
        and abs(cl_error) <= 0.02
        and math.isfinite(area)
        and math.isfinite(area_min)
        and math.isfinite(area_max)
        and area_min <= area <= area_max
    )


def selector_candidate(
    record: Mapping[str, Any], *, pool_id: str, method: str, seed: int
) -> Dict[str, Any]:
    row = dict(record)
    row.update(
        {
            "candidate_id": f"{pool_id}_{method}_seed{seed}_eval{int(record.get('eval_index') or 0)}",
            "pool_id": pool_id,
            "algorithm_seed": int(seed),
            "source_method": method,
            "aero_valid": truth(record.get("aero_valid", math.isfinite(finite(record.get("ld_mean"))))),
            "engineering_feasible": engineering_feasible(record),
            "area_quality": finite(record.get("area_quality")),
            "ld_quality": finite(record.get("ld_quality"), finite(record.get("ld_norm01"))),
        }
    )
    return row


def selected_row(
    condition: Mapping[str, Any], selection: Mapping[str, Any], *, method: str, seed: int
) -> Dict[str, Any]:
    feasible = engineering_feasible(selection)
    q_area = finite(selection.get("q_area"))
    cl_error = finite(selection.get("cl_error_rel"))
    return {
        "condition_id": condition["condition_id"],
        "source_condition_id": condition.get("source_condition_id", ""),
        "group_id": condition["group_id"],
        "regime": condition["regime"],
        "extrapolated_variables": condition.get("extrapolated_variables", ""),
        "weight_rank": condition.get("weight_rank", ""),
        "cl_scale": float(condition["cl_scale"]),
        "target_cl": float(condition["target_cl"]),
        "ld_weight": float(condition["ld_weight"]),
        "area_weight": float(condition["area_weight"]),
        "area_target_ratio": float(condition["area_target_ratio"]),
        "method": method,
        "algorithm_seed": int(seed),
        "aero_valid": truth(selection.get("aero_valid", False)),
        "cl_feasible": bool(math.isfinite(cl_error) and abs(cl_error) <= 0.02),
        "area_feasible": truth(selection.get("is_area_feasible", False)),
        "engineering_feasible": feasible,
        "high_quality_qarea49": bool(feasible and math.isfinite(q_area) and q_area >= 49.0),
        "selected_eval_index": selection.get("eval_index"),
        "source_candidate_id": selection.get("candidate_id"),
        "cl": finite(selection.get("cl_cruise")),
        "cd": finite(selection.get("cd_cruise")),
        "ld": finite(selection.get("ld_mean")),
        "cl_error_rel": cl_error,
        "abs_cl_error_pct": 100.0 * abs(cl_error) if math.isfinite(cl_error) else float("nan"),
        "q_area": q_area,
        "area_value": finite(selection.get("area")),
        "area_target_error_normalized": finite(selection.get("area_target_error_normalized")),
        "ld_quality": finite(selection.get("ld_quality"), finite(selection.get("ld_norm01"))),
        "area_quality": finite(selection.get("area_quality")),
        "shared_pool_selection_score": finite(selection.get("shared_pool_selection_score")),
        "shared_pool_raw_candidate_count": selection.get("shared_pool_raw_candidate_count"),
        "shared_pool_unique_candidate_count": selection.get("shared_pool_unique_candidate_count"),
        "shared_pool_pareto_candidate_count": selection.get("shared_pool_pareto_candidate_count"),
        "selection_protocol": "same frozen shared-pool normalized weighted sum as PPO",
        "params": selection.get("params") or [],
    }


def failed_selected_row(
    condition: Mapping[str, Any], *, method: str, seed: int, error: str
) -> Dict[str, Any]:
    return {
        "condition_id": condition["condition_id"],
        "source_condition_id": condition.get("source_condition_id", ""),
        "group_id": condition["group_id"],
        "regime": condition["regime"],
        "weight_rank": condition.get("weight_rank", ""),
        "ld_weight": float(condition["ld_weight"]),
        "area_weight": float(condition["area_weight"]),
        "method": method,
        "algorithm_seed": int(seed),
        "aero_valid": False,
        "cl_feasible": False,
        "area_feasible": False,
        "engineering_feasible": False,
        "high_quality_qarea49": False,
        "evaluation_error": error,
    }


def summarize_selected(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    def rate(field: str) -> float:
        return sum(truth(row.get(field)) for row in rows) / len(rows) if rows else 0.0

    finite_ld = [value for row in rows if math.isfinite(value := finite(row.get("ld")))]
    finite_cl = [
        value for row in rows if math.isfinite(value := finite(row.get("abs_cl_error_pct")))
    ]
    return {
        "n_selected_outputs": len(rows),
        "aero_valid_rate": rate("aero_valid"),
        "cl_feasible_rate": rate("cl_feasible"),
        "area_feasible_rate": rate("area_feasible"),
        "engineering_feasible_rate": rate("engineering_feasible"),
        "high_quality_qarea49_rate": rate("high_quality_qarea49"),
        "mean_ld": mean(finite_ld) if finite_ld else None,
        "median_abs_cl_error_pct": sorted(finite_cl)[len(finite_cl) // 2] if finite_cl else None,
        "worst_abs_cl_error_pct": max(finite_cl) if finite_cl else None,
    }


def across_seeds(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_seed = {
        str(seed): summarize_selected(
            [row for row in rows if int(row["algorithm_seed"]) == seed]
        )
        for seed in sorted({int(row["algorithm_seed"]) for row in rows})
    }
    metrics = (
        "aero_valid_rate",
        "cl_feasible_rate",
        "area_feasible_rate",
        "engineering_feasible_rate",
        "high_quality_qarea49_rate",
        "mean_ld",
    )
    across = {}
    for metric in metrics:
        values = [float(summary[metric]) for summary in by_seed.values() if summary[metric] is not None]
        across[metric] = {
            "n_seeds": len(values),
            "mean": mean(values) if values else None,
            "sample_std": stdev(values) if len(values) > 1 else 0.0,
            "minimum": min(values) if values else None,
            "maximum": max(values) if values else None,
        }
    return {"by_seed": by_seed, "across_seed": across}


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
            "baseline_group_subset.csv"
        ),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--methods", nargs="+", choices=["nsga2", "moead"], default=["nsga2", "moead"])
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    protocol_path = project_path(args.protocol)
    conditions_path = project_path(args.conditions)
    protocol = load_protocol(protocol_path)
    expected_conditions = (protocol_path.parent / "baseline_group_subset.csv").resolve()
    if conditions_path != expected_conditions:
        raise ValueError(f"Baselines must use the frozen grouped subset: {expected_conditions}")
    conditions = read_condition_csv(conditions_path)
    validate_condition_rows(conditions, expected_split="baseline_subset")
    groups = grouped_conditions(conditions)
    frozen = protocol["traditional_baselines"]
    if sorted(args.seeds) != sorted(int(seed) for seed in frozen["algorithm_seeds"]):
        raise ValueError("All three frozen baseline seeds must be used")
    if sorted(args.methods) != sorted(str(method) for method in frozen["methods"]):
        raise ValueError("Both frozen baseline methods must be used")
    if int(args.population_size) != int(frozen["population_size"]):
        raise ValueError("Population size is frozen at 100")
    if int(args.generations) != int(frozen["generations"]):
        raise ValueError("Generation count is frozen at 10")
    if len(groups) != int(frozen["run_count"]) // (len(args.methods) * len(args.seeds)):
        raise ValueError("Grouped subset does not match the frozen baseline run count")

    if args.validate_only:
        total_runs = len(groups) * len(args.methods) * len(args.seeds)
        print("Shared-pool baseline protocol validation OK")
        print(f"Base-requirement groups: {len(groups)}")
        print(f"Target conditions: {len(conditions)}")
        print(f"Optimizer runs: {total_runs}")
        print(f"Nominal function evaluations: {total_runs * args.population_size * args.generations}")
        return

    output_dir = protocol_path.parent / "traditional_baselines_shared_pool"
    runs_dir = output_dir / "runs"
    manifest_path = output_dir / "baseline_manifest.json"
    run_summary_path = output_dir / "baseline_run_summary.csv"
    selected_path = output_dir / "baseline_selected_outputs.csv"
    preference_path = output_dir / "baseline_preference_groups.csv"
    failure_path = output_dir / "baseline_selected_failures.csv"
    report_path = output_dir / "baseline_report.json"
    if report_path.exists():
        raise SystemExit("The completed shared-pool baseline experiment is immutable")
    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume:
        raise SystemExit("Baseline outputs already exist. Continue with --resume")
    runs_dir.mkdir(parents=True, exist_ok=True)

    nominal_budget = int(args.population_size * args.generations)
    manifest = {
        "pymoo_version": package_version("pymoo"),
        "schema_version": artifact_schema(
            str(protocol["schema_version"]), "baseline-manifest"
        ),
        "protocol_path": portable_path(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "conditions_path": portable_path(conditions_path),
        "conditions_sha256": sha256_file(conditions_path),
        "methods": list(args.methods),
        "algorithm_seeds": [int(seed) for seed in args.seeds],
        "population_size": int(args.population_size),
        "generations": int(args.generations),
        "nominal_function_evaluations_per_run": nominal_budget,
        "nsga2_parameters": NSGA2_PARAMETERS,
        "moead_parameters": MOEAD_PARAMETERS,
        "final_population_reevaluation": False,
        "postprocess_aero_solver_calls_allowed": 0,
        "run_once_per_base_requirement": True,
        "same_evaluation_history_reused_for_all_five_weights": True,
        "selection": "frozen engineering filter + Pareto prune + normalized weighted sum",
    }
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            if json.load(handle) != manifest:
                raise RuntimeError("Baseline configuration changed after the first run")
    else:
        write_json_atomic(manifest_path, manifest)
    manifest_hash = sha256_file(manifest_path)

    configuration = protocol["training_configuration"]
    run_wrappers: list[Dict[str, Any]] = []
    run_index = 0
    total_runs = len(groups) * len(args.methods) * len(args.seeds)
    for pool_id, members in groups:
        representative = members[0]
        condition = neutral_condition(representative, pool_id)
        for method_key in args.methods:
            method = "NSGA-II" if method_key == "nsga2" else "MOEA/D"
            for seed in args.seeds:
                run_index += 1
                run_path = runs_dir / pool_id / f"{method_key}_seed_{seed}.json.gz"
                if args.resume and run_path.exists():
                    wrapper = read_gzip_json(run_path)
                    if wrapper.get("manifest_sha256") != manifest_hash:
                        raise RuntimeError(f"Stale run file: {run_path}")
                    run_wrappers.append(wrapper)
                    print(f"RESUME {run_index:02d}/{total_runs} {pool_id} {method} seed={seed}")
                    continue

                print(
                    f"RUN {run_index:02d}/{total_runs} {pool_id} {method} "
                    f"seed={seed} nominal_budget={nominal_budget}"
                )
                env = make_env(
                    condition_pool=[condition],
                    sample_condition_on_reset=False,
                    training=False,
                    reward_mode=str(configuration["reward_mode"]),
                    design_score_quality_floor=float(configuration["design_score_quality_floor"]),
                    cl_gate_power=float(configuration["cl_gate_power"]),
                    constraint_combination=str(configuration["constraint_combination"]),
                    cl_violation_penalty=float(configuration["cl_violation_penalty"]),
                    area_violation_penalty=float(configuration["area_violation_penalty"]),
                )
                env.set_condition(condition)
                initialization_calls = int(env.aero_solver_call_count)
                calls_before = int(env.aero_solver_call_count)
                result: Mapping[str, Any] | None = None
                error = ""
                try:
                    if method_key == "nsga2":
                        result = run_nsga2(
                            env,
                            args.population_size,
                            args.generations,
                            seed,
                            verbose=False,
                            crossover_probability=0.9,
                            crossover_eta=15.0,
                            mutation_probability=None,
                            mutation_eta=20.0,
                            collect_final_population=False,
                            normalized_objectives=True,
                        )
                    else:
                        result = run_moead(
                            env,
                            args.population_size,
                            args.generations,
                            seed,
                            verbose=False,
                            collect_final_population=False,
                            normalized_objectives=True,
                        )
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    print(f"  ERROR: {error}")
                solver_calls = int(env.aero_solver_call_count) - calls_before
                history = list((result or {}).get("evaluation_history") or [])
                if result is not None and (result.get("final_population") or []):
                    raise RuntimeError("Final-population reevaluations are forbidden by the frozen protocol")
                run_summary = {
                    "pool_id": pool_id,
                    "regime": representative["regime"],
                    "method": method,
                    "method_key": method_key,
                    "algorithm_seed": int(seed),
                    "optimizer_function_evaluations": len(history),
                    "environment_initialization_aero_calls": initialization_calls,
                    "optimizer_aero_solver_calls": solver_calls,
                    "postprocess_aero_solver_calls": max(0, solver_calls - len(history)),
                    "invalid_aero_evaluations": sum(
                        not truth(row.get("aero_valid", False)) for row in history
                    ),
                    "engineering_feasible_candidates": sum(
                        engineering_feasible(row) for row in history
                    ),
                    "evaluation_error": error,
                }
                wrapper = {
                    "manifest_sha256": manifest_hash,
                    "pool_id": pool_id,
                    "condition_group": members,
                    "method": method,
                    "method_key": method_key,
                    "algorithm_seed": int(seed),
                    "algorithm_result": result,
                    "run_summary": run_summary,
                }
                write_gzip_json_atomic(run_path, wrapper)
                run_wrappers.append(wrapper)
                print(
                    f"  evaluations={len(history)} solver_calls={solver_calls} "
                    f"feasible_candidates={run_summary['engineering_feasible_candidates']}"
                )

    run_summaries = [dict(wrapper["run_summary"]) for wrapper in run_wrappers]
    selected_rows: list[Dict[str, Any]] = []
    preference_rows: list[Dict[str, Any]] = []
    for wrapper in run_wrappers:
        members = list(wrapper["condition_group"])
        method = str(wrapper["method"])
        seed = int(wrapper["algorithm_seed"])
        pool_id = str(wrapper["pool_id"])
        result = wrapper.get("algorithm_result") or {}
        candidates = [
            selector_candidate(row, pool_id=pool_id, method=method, seed=seed)
            for row in result.get("evaluation_history") or []
        ]
        try:
            selection = select_for_weights(
                candidates, [float(row["ld_weight"]) for row in members]
            )
            outputs = [
                selected_row(condition, chosen, method=method, seed=seed)
                for condition, chosen in zip(members, selection["selections"])
            ]
            selected_rows.extend(outputs)
            preference_rows.append(
                {
                    "group_id": pool_id,
                    "regime": members[0]["regime"],
                    "method": method,
                    "algorithm_seed": seed,
                    **monotonicity_report(selection["selections"]),
                }
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            selected_rows.extend(
                failed_selected_row(row, method=method, seed=seed, error=error)
                for row in members
            )
            preference_rows.append(
                {
                    "group_id": pool_id,
                    "regime": members[0]["regime"],
                    "method": method,
                    "algorithm_seed": seed,
                    "both_monotonic": False,
                    "selection_error": error,
                }
            )

    run_summaries.sort(key=lambda row: (row["pool_id"], row["method"], row["algorithm_seed"]))
    selected_rows.sort(key=lambda row: (row["condition_id"], row["method"], row["algorithm_seed"]))
    preference_rows.sort(key=lambda row: (row["group_id"], row["method"], row["algorithm_seed"]))
    failures = [row for row in selected_rows if not truth(row.get("engineering_feasible"))]
    write_rows_csv(run_summary_path, run_summaries)
    write_rows_csv(selected_path, selected_rows)
    write_rows_csv(preference_path, preference_rows)
    write_rows_csv(failure_path, failures)

    methods = sorted({str(row["method"]) for row in selected_rows})
    total_evaluations = sum(int(row["optimizer_function_evaluations"]) for row in run_summaries)
    total_initialization = sum(
        int(row["environment_initialization_aero_calls"]) for row in run_summaries
    )
    total_postprocess = sum(int(row["postprocess_aero_solver_calls"]) for row in run_summaries)
    report = {
        "schema_version": artifact_schema(
            str(protocol["schema_version"]), "traditional-baseline-report"
        ),
        "protocol_path": portable_path(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "manifest_path": portable_path(manifest_path),
        "manifest_sha256": manifest_hash,
        "run_count": len(run_summaries),
        "target_output_count": len(selected_rows),
        "nominal_optimizer_function_evaluations": int(frozen["nominal_total_function_evaluations"]),
        "actual_optimizer_function_evaluations": total_evaluations,
        "environment_initialization_aero_calls": total_initialization,
        "postprocess_aero_solver_calls": total_postprocess,
        "actual_total_aero_solver_calls": sum(
            int(row["optimizer_aero_solver_calls"]) for row in run_summaries
        ) + total_initialization,
        "overall_by_method": {
            method: summarize_selected([row for row in selected_rows if row["method"] == method])
            for method in methods
        },
        "randomness_by_method": {
            method: across_seeds([row for row in selected_rows if row["method"] == method])
            for method in methods
        },
        "preference_by_method": {
            method: {
                "group_seed_trials": len(method_rows),
                "both_monotonic_rate": mean(truth(row.get("both_monotonic")) for row in method_rows),
                "ld_strict_endpoint_response_rate": mean(
                    truth(row.get("ld_strict_endpoint_response")) for row in method_rows
                ),
                "area_strict_endpoint_response_rate": mean(
                    truth(row.get("area_strict_endpoint_response")) for row in method_rows
                ),
                "mean_distinct_selected_candidates": mean(
                    finite(row.get("distinct_selected_candidates"), 0.0) for row in method_rows
                ),
            }
            for method in methods
            for method_rows in [[row for row in preference_rows if row["method"] == method]]
        },
        "selected_failure_count": len(failures),
        "budget_policy": (
            "Each method/seed runs once per base requirement; its true evaluation history is reused "
            "for all five weights; final populations are not reevaluated; initialization is counted."
        ),
        "output_files": {
            path.name: {"path": portable_path(path), "sha256": sha256_file(path)}
            for path in (run_summary_path, selected_path, preference_path, failure_path)
        },
    }
    write_json_atomic(report_path, report)
    print(f"\nShared-pool traditional baselines complete: {report_path}")
    print(f"Actual optimizer evaluations: {total_evaluations}")
    print(f"Postprocess XFOIL calls: {total_postprocess}")


if __name__ == "__main__":
    main()
