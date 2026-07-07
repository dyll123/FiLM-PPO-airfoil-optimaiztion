"""Run an NSGA-II baseline on the same CST airfoil task used by train_rl.py.

The baseline uses the current environment's objective definition:
  - maximize mean L/D
  - maximize q_area
  - constrain target-Cl tracking through cl_tolerance_rel

Outputs:
  - results/nsga2_baseline.json
  - results/nsga2_pareto_front.csv
  - updates/appends results/method_comparison.json for plot_paper_results.py

This script prefers pymoo when available. If pymoo is unavailable, install it
in the project environment with:
  pip install pymoo
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.multi_objective_env import EpisodeCondition
from train_rl import build_condition_pool, make_env, to_serializable


def require_pymoo():
    try:
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.optimize import minimize
        from pymoo.termination import get_termination
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "pymoo is required for the NSGA-II baseline. "
            "Install it in your project environment with: pip install pymoo"
        ) from exc
    return ElementwiseProblem, NSGA2, minimize, get_termination


def safe_float(value, default=np.nan) -> float:
    try:
        out = float(value)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def condition_from_name(name: str, baseline_target_cl: float) -> EpisodeCondition:
    if name == "default":
        return EpisodeCondition(
            target_cl=float(baseline_target_cl),
            ld_ratio=0.60,
            area=0.40,
            area_min_ratio=0.975,
            area_max_ratio=1.035,
            name="nsga2_default",
        )
    raise ValueError(f"Unknown condition preset: {name}")


def evaluate_params(env, params: np.ndarray) -> Dict:
    params = np.asarray(params, dtype=np.float32)
    env.params = np.clip(params, env.param_low, env.param_high)
    objectives = env._evaluate_objectives()
    cl_violation = max(0.0, abs(float(objectives["cl_error_rel"])) - float(env.cl_tolerance_rel))
    feasible = bool(objectives["aero_valid"] and cl_violation <= 0.0)
    return {
        **to_serializable(objectives),
        "params": env.params.tolist(),
        "constraint_violation": float(cl_violation),
        "is_feasible": feasible,
    }


def is_non_dominated(candidate: Dict, other: Dict) -> bool:
    return (
        safe_float(other["ld_mean"]) >= safe_float(candidate["ld_mean"])
        and safe_float(other["q_area"]) >= safe_float(candidate["q_area"])
        and (
            safe_float(other["ld_mean"]) > safe_float(candidate["ld_mean"])
            or safe_float(other["q_area"]) > safe_float(candidate["q_area"])
        )
    )


def extract_feasible_front(records: Sequence[Dict]) -> List[Dict]:
    feasible = [row for row in records if bool(row.get("is_feasible", False))]
    front = []
    for row in feasible:
        if not any(other is not row and is_non_dominated(row, other) for other in feasible):
            front.append(row)
    return sorted(front, key=lambda x: (safe_float(x["ld_mean"]), safe_float(x["q_area"])))


def summarize_method(records: Sequence[Dict], front: Sequence[Dict], evaluations: int) -> Dict:
    feasible = [row for row in records if bool(row.get("is_feasible", False))]
    best = max(feasible, key=lambda x: safe_float(x["ld_mean"]), default=None)
    q_best = max(feasible, key=lambda x: safe_float(x["q_area"]), default=None)
    return {
        "method": "NSGA-II",
        "best_ld": safe_float(best.get("ld_mean")) if best else None,
        "best_q_area": safe_float(q_best.get("q_area")) if q_best else None,
        "q_area": safe_float(best.get("q_area")) if best else None,
        "cl_error_abs": abs(safe_float(best.get("cl_error_rel"))) if best else None,
        "feasible_rate": float(len(feasible) / max(len(records), 1)),
        "pareto_size": int(len(front)),
        "function_evaluations": int(evaluations),
    }


def save_csv(path: Path, rows: Sequence[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "ld_mean",
        "q_area",
        "cl_cruise",
        "cd_cruise",
        "target_cl",
        "cl_error_rel",
        "gate_cl",
        "area",
        "area_min",
        "area_max",
        "area_score_raw",
        "constraint_violation",
        "is_feasible",
        "params",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = {key: row.get(key) for key in fieldnames}
            if isinstance(out.get("params"), list):
                out["params"] = json.dumps(out["params"])
            writer.writerow(out)


def upsert_method_comparison(path: Path, summary: Dict):
    existing = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        existing = data.get("methods", data) if isinstance(data, dict) else data
        if not isinstance(existing, list):
            existing = []

    filtered = [row for row in existing if row.get("method") != summary.get("method")]
    filtered.append(summary)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_serializable(filtered), f, ensure_ascii=False, indent=2)


def run_nsga2(condition: EpisodeCondition, population_size: int, generations: int, seed: int) -> Dict:
    ElementwiseProblem, NSGA2, minimize, get_termination = require_pymoo()

    env = make_env(condition_pool=[condition], sample_condition_on_reset=False, training=False)
    env.set_condition(condition)
    xl = env.param_low.astype(float)
    xu = env.param_high.astype(float)
    all_records: List[Dict] = []

    class AirfoilProblem(ElementwiseProblem):
        def __init__(self):
            super().__init__(
                n_var=len(xl),
                n_obj=2,
                n_ieq_constr=1,
                xl=xl,
                xu=xu,
            )

        def _evaluate(self, x, out, *args, **kwargs):
            record = evaluate_params(env, np.asarray(x, dtype=np.float32))
            all_records.append(record)
            out["F"] = np.array([-safe_float(record["ld_mean"], -1e9), -safe_float(record["q_area"], -1e9)])
            out["G"] = np.array([safe_float(record["constraint_violation"], 1e9)])

    problem = AirfoilProblem()
    algorithm = NSGA2(pop_size=int(population_size), eliminate_duplicates=True)
    termination = get_termination("n_gen", int(generations))
    result = minimize(problem, algorithm, termination, seed=int(seed), verbose=True)

    final_records = []
    if result.X is not None:
        xs = np.atleast_2d(result.X)
        final_records = [evaluate_params(env, x) for x in xs]

    combined = all_records + final_records
    front = extract_feasible_front(combined)
    summary = summarize_method(combined, front, evaluations=len(all_records))

    return {
        "condition": asdict(condition),
        "population_size": int(population_size),
        "generations": int(generations),
        "seed": int(seed),
        "evaluations": int(len(all_records)),
        "summary": summary,
        "pareto_front": front,
        "all_records_count": int(len(combined)),
    }


def main():
    parser = argparse.ArgumentParser(description="Run NSGA-II baseline for CST airfoil optimisation.")
    parser.add_argument("--condition", default="default", help="Condition preset. Currently supported: default")
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    results_dir = (PROJECT_ROOT / args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    bootstrap_env = make_env(condition_pool=None, sample_condition_on_reset=False, training=False)
    baseline_target_cl = float(bootstrap_env.baseline_cl)
    condition = condition_from_name(args.condition, baseline_target_cl)

    output = run_nsga2(
        condition=condition,
        population_size=args.population_size,
        generations=args.generations,
        seed=args.seed,
    )

    with open(results_dir / "nsga2_baseline.json", "w", encoding="utf-8") as f:
        json.dump(to_serializable(output), f, ensure_ascii=False, indent=2)

    save_csv(results_dir / "nsga2_pareto_front.csv", output["pareto_front"])
    upsert_method_comparison(results_dir / "method_comparison.json", output["summary"])

    print("\n========== NSGA-II Baseline Summary ==========")
    print(json.dumps(to_serializable(output["summary"]), ensure_ascii=False, indent=2))
    print(f"Saved: {results_dir / 'nsga2_baseline.json'}")
    print(f"Saved: {results_dir / 'nsga2_pareto_front.csv'}")
    print(f"Updated: {results_dir / 'method_comparison.json'}")


if __name__ == "__main__":
    main()
