"""Run the baseline-centered equal-budget EA control for the paper revision.

This sidecar experiment leaves the frozen random-initialization baseline
untouched.  Every initial population is centered on the CST-fitted NACA 2412
baseline, contains the exact baseline once, and uses a Gaussian perturbation
whose standard deviation equals the policy environment's physical one-step
action scale.  The default 40 x 25 setting retains the 1,000-evaluation budget
while giving the population methods more evolutionary generations.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version as package_version
import csv
import gzip
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_traditional_baselines import (  # noqa: E402
    PymooAirfoilRunner,
    annotate_evaluation_history,
    extract_feasible_front,
    require_pymoo,
    summarize_method,
)
from scripts.run_v8_shared_pool_baselines import (  # noqa: E402
    engineering_feasible,
    failed_selected_row,
    grouped_conditions,
    load_protocol,
    neutral_condition,
    project_path,
    read_gzip_json,
    selected_row,
    selector_candidate,
    truth,
    write_gzip_json_atomic,
    write_rows_csv,
)
from src.optimization.continuous_benchmark import (  # noqa: E402
    json_safe,
    sha256_file,
    write_json_atomic,
)
from src.optimization.shared_candidate_pool import (  # noqa: E402
    monotonicity_report,
    select_for_weights,
)
from src.optimization.v7_continuous_benchmark import (  # noqa: E402
    read_condition_csv,
    validate_condition_rows,
)
from train_rl import make_env  # noqa: E402


SCHEMA_VERSION = "baseline-centered-ea-control-v1"
DEFAULT_PROTOCOL = (
    "results/reviewer_revision_v9_markov_fix/final_blind_v9/protocol.json"
)
DEFAULT_CONDITIONS = (
    "results/reviewer_revision_v9_markov_fix/final_blind_v9/"
    "baseline_group_subset.csv"
)
DEFAULT_OUTPUT = (
    "results/reviewer_revision_v9_markov_fix/final_blind_v9/"
    "baseline_centered_ea_control"
)


def finite(value: Any, default: float = float("nan")) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def centered_population(env, population_size: int, seed: int, sigma: float) -> np.ndarray:
    """Return a deterministic clipped baseline-centered initial population."""
    rng = np.random.default_rng(int(seed))
    baseline = np.asarray(env.baseline, dtype=float)
    low = np.asarray(env.param_low, dtype=float)
    high = np.asarray(env.param_high, dtype=float)
    population = baseline + rng.normal(
        loc=0.0,
        scale=float(sigma),
        size=(int(population_size), baseline.size),
    )
    population = np.clip(population, low, high)
    population[0] = baseline
    return population


def console_progress_callback(generations: int, nominal_evaluations: int):
    """Create a compact generation/evaluation progress bar for foreground runs."""
    from pymoo.core.callback import Callback

    class ConsoleProgress(Callback):
        def notify(self, algorithm) -> None:
            generation = min(int(getattr(algorithm, "n_gen", 0)), int(generations))
            evaluations = min(
                int(getattr(getattr(algorithm, "evaluator", None), "n_eval", 0)),
                int(nominal_evaluations),
            )
            fraction = evaluations / max(int(nominal_evaluations), 1)
            width = 30
            filled = min(width, int(round(width * fraction)))
            bar = "#" * filled + "-" * (width - filled)
            print(
                f"\r  [{bar}] gen {generation:02d}/{int(generations):02d} "
                f"eval {evaluations:04d}/{int(nominal_evaluations):04d} "
                f"({100.0 * fraction:5.1f}%)",
                end="",
                flush=True,
            )
            if generation >= int(generations) or evaluations >= int(nominal_evaluations):
                print(flush=True)

    return ConsoleProgress()


def run_seeded_nsga2(
    env,
    population_size: int,
    generations: int,
    seed: int,
    sampling: np.ndarray,
    show_progress: bool = False,
) -> Dict[str, Any]:
    ElementwiseProblem, NSGA2, _, minimize, get_termination, _, _, SBX, PM = require_pymoo()
    runner = PymooAirfoilRunner(
        env,
        "NSGA-II",
        ElementwiseProblem,
        normalized_objectives=True,
    )
    mutation_probability = 1.0 / float(len(env.param_low))
    algorithm = NSGA2(
        pop_size=int(population_size),
        sampling=np.asarray(sampling, dtype=float),
        crossover=SBX(prob=0.9, eta=15.0),
        mutation=PM(prob=mutation_probability, eta=20.0),
        eliminate_duplicates=True,
    )
    result = minimize(
        runner.problem,
        algorithm,
        get_termination("n_gen", int(generations)),
        seed=int(seed),
        verbose=False,
        callback=(
            console_progress_callback(generations, population_size * generations)
            if show_progress
            else None
        ),
    )
    history = annotate_evaluation_history(runner.records, "NSGA-II")
    front = extract_feasible_front(history)
    return {
        "summary": summarize_method("NSGA-II", history, front, evaluations=len(history)),
        "pareto_front": front,
        "evaluation_history": history,
        "final_population": [],
        "evaluations": len(history),
        "algorithm_parameters": {
            "population_size": int(population_size),
            "generations": int(generations),
            "seed": int(seed),
            "sampling": "CST-baseline-centered Gaussian",
            "sampling_sigma": float(env.action_scale),
            "exact_baseline_included": True,
            "crossover": "SBX",
            "crossover_probability": 0.9,
            "crossover_eta": 15.0,
            "mutation": "PM",
            "mutation_probability": mutation_probability,
            "mutation_eta": 20.0,
            "objective_space": "normalized_ld_quality_and_area_quality",
            "final_population_reevaluated": False,
        },
    }


def run_seeded_moead(
    env,
    population_size: int,
    generations: int,
    seed: int,
    sampling: np.ndarray,
    show_progress: bool = False,
) -> Dict[str, Any]:
    ElementwiseProblem, _, MOEAD, minimize, get_termination, get_reference_directions, _, _, _ = require_pymoo()
    runner = PymooAirfoilRunner(
        env,
        "MOEA/D",
        ElementwiseProblem,
        constrained=False,
        normalized_objectives=True,
    )
    ref_dirs = get_reference_directions(
        "das-dennis", 2, n_partitions=max(1, int(population_size) - 1)
    )
    algorithm = MOEAD(
        ref_dirs=ref_dirs,
        n_neighbors=min(15, max(1, len(ref_dirs) - 1)),
        prob_neighbor_mating=0.7,
        sampling=np.asarray(sampling, dtype=float),
    )
    result = minimize(
        runner.problem,
        algorithm,
        get_termination("n_gen", int(generations)),
        seed=int(seed),
        verbose=False,
        callback=(
            console_progress_callback(generations, population_size * generations)
            if show_progress
            else None
        ),
    )
    history = annotate_evaluation_history(runner.records, "MOEA/D")
    front = extract_feasible_front(history)
    return {
        "summary": summarize_method("MOEA/D", history, front, evaluations=len(history)),
        "pareto_front": front,
        "evaluation_history": history,
        "final_population": [],
        "evaluations": len(history),
        "algorithm_parameters": {
            "population_size": int(population_size),
            "generations": int(generations),
            "seed": int(seed),
            "sampling": "CST-baseline-centered Gaussian",
            "sampling_sigma": float(env.action_scale),
            "exact_baseline_included": True,
            "reference_directions": "das-dennis",
            "reference_direction_partitions": max(1, int(population_size) - 1),
            "n_neighbors": min(15, max(1, len(ref_dirs) - 1)),
            "prob_neighbor_mating": 0.7,
            "constraint_handling": "objective_penalty_1e3",
            "objective_space": "normalized_ld_quality_and_area_quality",
            "final_population_reevaluated": False,
        },
    }


def summarize_outputs(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    finite_rows = [row for row in rows if math.isfinite(finite(row.get("ld")))]
    return {
        "n_selected_outputs": len(rows),
        "engineering_feasibility_rate": (
            mean(truth(row.get("engineering_feasible")) for row in rows) if rows else 0.0
        ),
        "mean_ld": mean(finite(row.get("ld")) for row in finite_rows) if finite_rows else None,
        "mean_utility": (
            mean(finite(row.get("shared_pool_selection_score")) for row in finite_rows)
            if finite_rows
            else None
        ),
        "mean_area_quality": (
            mean(finite(row.get("area_quality")) for row in finite_rows)
            if finite_rows
            else None
        ),
        "median_abs_cl_error_pct": (
            float(np.median([finite(row.get("abs_cl_error_pct")) for row in finite_rows]))
            if finite_rows
            else None
        ),
    }


def across_seed_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    seeds = sorted({int(row["algorithm_seed"]) for row in rows})
    by_seed = {
        str(seed): summarize_outputs(
            [row for row in rows if int(row["algorithm_seed"]) == seed]
        )
        for seed in seeds
    }
    output: Dict[str, Any] = {"by_seed": by_seed, "across_seed": {}}
    for metric in (
        "engineering_feasibility_rate",
        "mean_ld",
        "mean_utility",
        "mean_area_quality",
        "median_abs_cl_error_pct",
    ):
        values = [
            float(item[metric])
            for item in by_seed.values()
            if item.get(metric) is not None
        ]
        output["across_seed"][metric] = {
            "n_seeds": len(values),
            "mean": mean(values) if values else None,
            "sample_std": stdev(values) if len(values) > 1 else 0.0,
        }
    return output


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_rows_csv(path, rows)


def configure_xfoil(executable: Path | None) -> None:
    if executable is None:
        return
    executable = executable.resolve()
    if not executable.is_file():
        raise FileNotFoundError(f"XFOIL executable not found: {executable}")
    os.environ["PATH"] = str(executable.parent) + os.pathsep + os.environ.get("PATH", "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default=DEFAULT_PROTOCOL)
    parser.add_argument("--conditions", default=DEFAULT_CONDITIONS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--xfoil-exe", default="")
    parser.add_argument("--population-size", type=int, default=40)
    parser.add_argument("--generations", type=int, default=25)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--methods", nargs="+", choices=["nsga2", "moead"], default=["nsga2", "moead"]
    )
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--progress",
        action="store_true",
        help="show pymoo generation/evaluation progress for each foreground run",
    )
    args = parser.parse_args()

    if args.population_size * args.generations != 1000:
        raise ValueError("The equal-budget control requires population_size * generations = 1000")
    if args.population_size < 4 or args.generations < 2:
        raise ValueError("Population and generation counts are too small for the control")

    configure_xfoil(Path(args.xfoil_exe) if args.xfoil_exe else None)
    protocol_path = project_path(args.protocol)
    conditions_path = project_path(args.conditions)
    output_dir = project_path(args.output)
    protocol = load_protocol(protocol_path)
    conditions = read_condition_csv(conditions_path)
    validate_condition_rows(conditions, expected_split="baseline_subset")
    groups = grouped_conditions(conditions)
    if len(groups) != 3:
        raise ValueError(f"Expected three frozen base-requirement groups, found {len(groups)}")

    configuration = protocol["training_configuration"]
    test_condition = neutral_condition(groups[0][1][0], groups[0][0])
    test_env = make_env(
        condition_pool=[test_condition],
        sample_condition_on_reset=False,
        training=False,
        reward_mode=str(configuration["reward_mode"]),
        design_score_quality_floor=float(configuration["design_score_quality_floor"]),
        cl_gate_power=float(configuration["cl_gate_power"]),
        constraint_combination=str(configuration["constraint_combination"]),
        cl_violation_penalty=float(configuration["cl_violation_penalty"]),
        area_violation_penalty=float(configuration["area_violation_penalty"]),
    )
    sigma = float(test_env.action_scale if args.sigma is None else args.sigma)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma must be finite and positive")
    preflight_population = centered_population(test_env, args.population_size, args.seeds[0], sigma)
    if not np.all(preflight_population >= test_env.param_low) or not np.all(
        preflight_population <= test_env.param_high
    ):
        raise RuntimeError("Preflight population escaped the CST bounds")

    total_runs = len(groups) * len(args.methods) * len(args.seeds)
    print("Baseline-centered EA control preflight OK")
    print(f"Protocol: {protocol_path}")
    print(f"Groups / methods / seeds / runs: {len(groups)} / {len(args.methods)} / {len(args.seeds)} / {total_runs}")
    print(f"Budget per run: {args.population_size} x {args.generations} = 1000")
    print(f"Gaussian sigma: {sigma:.8f} (environment action scale: {test_env.action_scale:.8f})")
    print(f"Exact CST baseline included: yes")
    if args.validate_only:
        return

    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "control_manifest.json"
    manifest = {
        "pymoo_version": package_version("pymoo"),
        "schema_version": SCHEMA_VERSION,
        "purpose": "baseline-centered equal-budget control; frozen random baselines remain unchanged",
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "conditions_path": str(conditions_path),
        "conditions_sha256": sha256_file(conditions_path),
        "methods": list(args.methods),
        "seeds": [int(seed) for seed in args.seeds],
        "population_size": int(args.population_size),
        "generations": int(args.generations),
        "function_evaluations_per_run": 1000,
        "initialization": {
            "type": "clipped Gaussian around CST-fitted NACA 2412 baseline",
            "sigma": sigma,
            "sigma_basis": (
                "equal to the environment physical one-step action scale"
                if args.sigma is None
                else "explicit command-line value"
            ),
            "exact_baseline_included": True,
            "all_population_members_baseline_centered": True,
        },
        "selection": "same engineering filter, Pareto pruning, and shared-pool weighted selection as the frozen comparison",
        "postprocess_aero_calls": 0,
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise RuntimeError("Control configuration changed after the first run")
    else:
        write_json_atomic(manifest_path, manifest)
    manifest_hash = sha256_file(manifest_path)

    wrappers: list[Dict[str, Any]] = []
    run_index = 0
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
                    wrappers.append(wrapper)
                    print(f"RESUME {run_index:02d}/{total_runs} {pool_id} {method} seed={seed}")
                    continue

                print(f"RUN {run_index:02d}/{total_runs} {pool_id} {method} seed={seed}", flush=True)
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
                sampling = centered_population(env, args.population_size, seed, sigma)
                initialization_calls = int(env.aero_solver_call_count)
                calls_before = int(env.aero_solver_call_count)
                result: Mapping[str, Any] | None = None
                error = ""
                try:
                    if method_key == "nsga2":
                        result = run_seeded_nsga2(
                            env,
                            args.population_size,
                            args.generations,
                            seed,
                            sampling,
                            show_progress=args.progress,
                        )
                    else:
                        result = run_seeded_moead(
                            env,
                            args.population_size,
                            args.generations,
                            seed,
                            sampling,
                            show_progress=args.progress,
                        )
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    print(f"  ERROR: {error}", flush=True)
                history = list((result or {}).get("evaluation_history") or [])
                solver_calls = int(env.aero_solver_call_count) - calls_before
                summary = {
                    "pool_id": pool_id,
                    "regime": representative["regime"],
                    "method": method,
                    "method_key": method_key,
                    "algorithm_seed": int(seed),
                    "population_size": int(args.population_size),
                    "generations": int(args.generations),
                    "sampling_sigma": sigma,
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
                    "run_summary": summary,
                }
                write_gzip_json_atomic(run_path, wrapper)
                wrappers.append(wrapper)
                print(
                    f"  evaluations={len(history)} solver_calls={solver_calls} "
                    f"feasible_candidates={summary['engineering_feasible_candidates']}",
                    flush=True,
                )

    run_summaries = [dict(wrapper["run_summary"]) for wrapper in wrappers]
    selected_rows: list[Dict[str, Any]] = []
    preference_rows: list[Dict[str, Any]] = []
    for wrapper in wrappers:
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
            chosen_rows = [
                selected_row(condition, chosen, method=method, seed=seed)
                for condition, chosen in zip(members, selection["selections"])
            ]
            for row in chosen_rows:
                row["initialization"] = "baseline-centered"
                row["population_size"] = int(args.population_size)
                row["generations"] = int(args.generations)
            selected_rows.extend(chosen_rows)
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

    run_summaries.sort(key=lambda row: (row["pool_id"], row["method"], row["algorithm_seed"]))
    selected_rows.sort(key=lambda row: (row["condition_id"], row["method"], row["algorithm_seed"]))
    preference_rows.sort(key=lambda row: (row["group_id"], row["method"], row["algorithm_seed"]))
    run_summary_path = output_dir / "control_run_summary.csv"
    selected_path = output_dir / "control_selected_outputs.csv"
    preference_path = output_dir / "control_preference_groups.csv"
    report_path = output_dir / "control_report.json"
    write_csv(run_summary_path, run_summaries)
    write_csv(selected_path, selected_rows)
    write_csv(preference_path, preference_rows)

    report = {
        "schema_version": SCHEMA_VERSION,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "run_count": len(run_summaries),
        "selected_output_count": len(selected_rows),
        "actual_optimizer_evaluations": sum(
            int(row["optimizer_function_evaluations"]) for row in run_summaries
        ),
        "actual_optimizer_aero_calls": sum(
            int(row["optimizer_aero_solver_calls"]) for row in run_summaries
        ),
        "selected_failure_count": sum(
            not truth(row.get("engineering_feasible")) for row in selected_rows
        ),
        "overall_by_method": {
            method: summarize_outputs(
                [row for row in selected_rows if row.get("method") == method]
            )
            for method in sorted({str(row.get("method")) for row in selected_rows})
        },
        "randomness_by_method": {
            method: across_seed_summary(
                [row for row in selected_rows if row.get("method") == method]
            )
            for method in sorted({str(row.get("method")) for row in selected_rows})
        },
        "output_files": {
            path.name: {"path": str(path), "sha256": sha256_file(path)}
            for path in (run_summary_path, selected_path, preference_path)
        },
    }
    write_json_atomic(report_path, json_safe(report))
    print(f"Baseline-centered control complete: {report_path}", flush=True)


if __name__ == "__main__":
    main()
