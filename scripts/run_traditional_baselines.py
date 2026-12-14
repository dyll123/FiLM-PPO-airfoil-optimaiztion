"""Run traditional optimisation baselines on the FiLM-PPO evaluation task.

The script evaluates five paper-comparison rows:
  - baseline NACA 2412
  - Sobol search
  - NSGA-II
  - MOEA/D
  - FiLM-PPO, loaded from results/best_design_summary.json when available

All optimisation baselines use the same CST design space, aerodynamic evaluator,
target-Cl gate, and L/D--q_area objective space as the RL environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.multi_objective_env import EpisodeCondition
from train_rl import make_env, to_serializable


def require_pymoo():
    try:
        from pymoo.algorithms.moo.moead import MOEAD
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.mutation.pm import PM
        from pymoo.operators.sampling.rnd import FloatRandomSampling
        from pymoo.optimize import minimize
        from pymoo.termination import get_termination
        from pymoo.util.ref_dirs import get_reference_directions
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "pymoo is required for NSGA-II and MOEA/D. "
            "Install project dependencies with: pip install -r requirements.txt"
        ) from exc
    return (
        ElementwiseProblem,
        NSGA2,
        MOEAD,
        minimize,
        get_termination,
        get_reference_directions,
        FloatRandomSampling,
        SBX,
        PM,
    )


def safe_float(value, default=np.nan) -> float:
    try:
        out = float(value)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def default_condition(baseline_target_cl: float) -> EpisodeCondition:
    return EpisodeCondition(
        target_cl=float(baseline_target_cl),
        ld_ratio=0.50,
        area=0.50,
        area_min_ratio=1.01,
        area_max_ratio=1.03,
        name="comparison_default",
    )


def evaluate_params(env, params: Iterable[float], method: str) -> Dict:
    params = np.asarray(list(params), dtype=np.float32)
    env.params = np.clip(params, env.param_low, env.param_high)
    objectives = env._evaluate_objectives()
    design_score, reward_components = env._calculate_reward(objectives)
    cl_violation = max(0.0, abs(float(objectives["cl_error_rel"])) - float(env.cl_tolerance_rel))
    area_violation = max(
        0.0,
        float(objectives.get("area_low_violation", 0.0)),
        float(objectives.get("area_high_violation", 0.0)),
    )
    cl_feasible = bool(objectives["aero_valid"] and cl_violation <= 0.0)
    area_feasible = bool(float(objectives["area_min"]) <= float(objectives["area"]) <= float(objectives["area_max"]))
    feasible = bool(cl_feasible and area_feasible)
    return {
        **to_serializable(objectives),
        "method": method,
        "params": env.params.tolist(),
        "reward": float(design_score),
        "design_score": float(design_score),
        "reward_components": to_serializable(reward_components),
        "constraint_violation": float(cl_violation + area_violation),
        "cl_constraint_violation": float(cl_violation),
        "area_constraint_violation": float(area_violation),
        "is_feasible": feasible,
        "is_cl_feasible": cl_feasible,
        "is_area_feasible": area_feasible,
        "is_engineering_feasible": feasible,
    }


def dominates(candidate: Dict, other: Dict) -> bool:
    return (
        safe_float(other.get("ld_mean")) >= safe_float(candidate.get("ld_mean"))
        and safe_float(other.get("q_area")) >= safe_float(candidate.get("q_area"))
        and (
            safe_float(other.get("ld_mean")) > safe_float(candidate.get("ld_mean"))
            or safe_float(other.get("q_area")) > safe_float(candidate.get("q_area"))
        )
    )


def extract_feasible_front(records: Sequence[Dict]) -> List[Dict]:
    feasible = [row for row in records if bool(row.get("is_feasible", False))]
    front = []
    for row in feasible:
        if not any(other is not row and dominates(row, other) for other in feasible):
            front.append(row)
    return sorted(front, key=lambda row: (safe_float(row.get("ld_mean")), safe_float(row.get("q_area"))))


def selection_design_score(record: Dict) -> float:
    """Design-score proxy used to select one representative table row."""
    direct = safe_float(record.get("design_score"), safe_float(record.get("reward"), np.nan))
    if np.isfinite(direct):
        return direct

    gate = safe_float(record.get("gate_total"), safe_float(record.get("gate_cl"), 1.0))
    ld_weight = safe_float(record.get("ld_weight"))
    area_weight = safe_float(record.get("area_weight"))
    ld_quality = safe_float(record.get("ld_quality"), safe_float(record.get("ld_norm01")))
    area_quality = safe_float(record.get("area_quality"))
    values = [gate, ld_weight, area_weight, ld_quality, area_quality]
    if not all(np.isfinite(value) for value in values):
        return -np.inf
    weighted_quality = float(np.clip(ld_weight * ld_quality + area_weight * area_quality, 0.0, 1.0))
    return float(25.0 * gate * (1.0 + weighted_quality))


def best_feasible_design(records: Sequence[Dict]) -> Optional[Dict]:
    feasible = [row for row in records if bool(row.get("is_feasible", False))]
    if feasible:
        return max(
            feasible,
            key=lambda row: (
                selection_design_score(row),
                safe_float(row.get("ld_mean"), -1e9),
                safe_float(row.get("q_area"), -1e9),
            ),
        )
    return max(
        records,
        key=lambda row: (
            selection_design_score(row),
            safe_float(row.get("ld_mean"), -1e9),
            safe_float(row.get("q_area"), -1e9),
        ),
        default=None,
    )


def annotate_evaluation_history(records: Sequence[Dict], method: str) -> List[Dict]:
    """Attach stable evaluation indices to true objective-function calls."""
    history = []
    for idx, row in enumerate(records, start=1):
        item = dict(row)
        item["method"] = method
        item["history_source"] = "evaluation"
        item["eval_index"] = int(idx)
        item["function_evaluation"] = int(idx)
        history.append(item)
    return history


def annotate_final_population(records: Sequence[Dict], method: str) -> List[Dict]:
    """Keep final algorithm snapshots separate from the evaluation history."""
    population = []
    for idx, row in enumerate(records, start=1):
        item = dict(row)
        item["method"] = method
        item["history_source"] = "final_population"
        item["population_index"] = int(idx)
        item["eval_index"] = None
        item["function_evaluation"] = None
        population.append(item)
    return population


def summarize_method(method: str, records: Sequence[Dict], front: Sequence[Dict], evaluations: int) -> Dict:
    best = best_feasible_design(records)
    feasible_count = sum(1 for row in records if bool(row.get("is_feasible", False)))
    return {
        "method": method,
        "best_ld": safe_float(best.get("ld_mean")) if best else None,
        "q_area": safe_float(best.get("q_area")) if best else None,
        "cl": safe_float(best.get("cl_cruise")) if best else None,
        "target_cl": safe_float(best.get("target_cl")) if best else None,
        "cl_error_rel": safe_float(best.get("cl_error_rel")) if best else None,
        "cl_error_abs": abs(safe_float(best.get("cl_error_rel"))) if best else None,
        "area": safe_float(best.get("area")) if best else None,
        "feasible": bool(best.get("is_feasible", False)) if best else False,
        "cl_feasible": bool(best.get("is_cl_feasible", best.get("is_feasible", False))) if best else False,
        "area_feasible": bool(best.get("is_area_feasible", False)) if best else False,
        "design_score": selection_design_score(best) if best else None,
        "selection_metric": "design_score",
        "feasible_rate": float(feasible_count / max(len(records), 1)),
        "pareto_size": int(len(front)),
        "function_evaluations": int(evaluations),
        "best_design": best,
    }


def run_baseline_airfoil(env) -> Dict:
    evaluation_history = annotate_evaluation_history([evaluate_params(env, env.baseline, "Baseline")], "Baseline airfoil")
    front = extract_feasible_front(evaluation_history)
    return {
        "summary": summarize_method("Baseline airfoil", evaluation_history, front, evaluations=1),
        "pareto_front": front or evaluation_history,
        "evaluation_history": evaluation_history,
        "final_population": [],
        "evaluations": 1,
    }


def sobol_samples(xl: np.ndarray, xu: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
    from scipy.stats import qmc

    sampler = qmc.Sobol(d=len(xl), scramble=True, seed=int(seed))
    power = max(1, int(math.ceil(math.log2(max(1, n_samples)))))
    unit = sampler.random_base2(power)[:n_samples]
    return qmc.scale(unit, xl, xu)


def run_sobol(env, n_samples: int, seed: int) -> Dict:
    records = [
        evaluate_params(env, sample, "Sobol")
        for sample in sobol_samples(env.param_low.astype(float), env.param_high.astype(float), n_samples, seed)
    ]
    evaluation_history = annotate_evaluation_history(records, "Sobol")
    front = extract_feasible_front(evaluation_history)
    return {
        "summary": summarize_method("Sobol", evaluation_history, front, evaluations=len(evaluation_history)),
        "pareto_front": front,
        "evaluation_history": evaluation_history,
        "final_population": [],
        "evaluations": len(evaluation_history),
    }


class PymooAirfoilRunner:
    def __init__(
        self,
        env,
        method: str,
        elementwise_problem,
        constrained: bool = True,
        constraint_penalty: float = 1.0e3,
        normalized_objectives: bool = False,
    ):
        self.env = env
        self.method = method
        self.constrained = bool(constrained)
        self.constraint_penalty = float(constraint_penalty)
        self.normalized_objectives = bool(normalized_objectives)
        self.records: List[Dict] = []
        xl = env.param_low.astype(float)
        xu = env.param_high.astype(float)

        runner = self

        class AirfoilProblem(elementwise_problem):
            def __init__(self):
                n_ieq_constr = 2 if runner.constrained else 0
                super().__init__(n_var=len(xl), n_obj=2, n_ieq_constr=n_ieq_constr, xl=xl, xu=xu)

            def _evaluate(self, x, out, *args, **kwargs):
                record = evaluate_params(runner.env, np.asarray(x, dtype=np.float32), runner.method)
                runner.records.append(record)
                cl_constraint_violation = safe_float(record.get("cl_constraint_violation"), 1e9)
                area_constraint_violation = safe_float(record.get("area_constraint_violation"), 1e9)
                constraint_violation = cl_constraint_violation + area_constraint_violation
                penalty = 0.0 if runner.constrained else runner.constraint_penalty * constraint_violation
                if runner.normalized_objectives:
                    objectives = (
                        safe_float(record.get("ld_quality"), safe_float(record.get("ld_norm01"), -1e9)),
                        safe_float(record.get("area_quality"), -1e9),
                    )
                else:
                    objectives = (
                        safe_float(record.get("ld_mean"), -1e9),
                        safe_float(record.get("q_area"), -1e9),
                    )
                out["F"] = np.array([-objectives[0] + penalty, -objectives[1] + penalty])
                if runner.constrained:
                    out["G"] = np.array([cl_constraint_violation, area_constraint_violation])

        self.problem = AirfoilProblem()

    def collect_result_records(self, result) -> List[Dict]:
        if result.X is None:
            return []
        return [
            evaluate_params(self.env, np.asarray(x, dtype=np.float32), self.method)
            for x in np.atleast_2d(result.X)
        ]


def run_nsga2(
    env,
    population_size: int,
    generations: int,
    seed: int,
    verbose: bool = True,
    crossover_probability: float = 0.9,
    crossover_eta: float = 15.0,
    mutation_probability: Optional[float] = None,
    mutation_eta: float = 20.0,
    collect_final_population: bool = True,
    normalized_objectives: bool = False,
) -> Dict:
    ElementwiseProblem, NSGA2, _, minimize, get_termination, _, Sampling, Crossover, Mutation = require_pymoo()
    runner = PymooAirfoilRunner(
        env,
        "NSGA-II",
        ElementwiseProblem,
        normalized_objectives=normalized_objectives,
    )
    if mutation_probability is None:
        mutation_probability = 1.0 / float(len(env.param_low))
    algorithm = NSGA2(
        pop_size=int(population_size),
        sampling=Sampling(),
        crossover=Crossover(prob=float(crossover_probability), eta=float(crossover_eta)),
        mutation=Mutation(prob=float(mutation_probability), eta=float(mutation_eta)),
        eliminate_duplicates=True,
    )
    result = minimize(
        runner.problem,
        algorithm,
        get_termination("n_gen", int(generations)),
        seed=int(seed),
        verbose=bool(verbose),
    )
    evaluation_history = annotate_evaluation_history(runner.records, "NSGA-II")
    final_population = (
        annotate_final_population(runner.collect_result_records(result), "NSGA-II")
        if collect_final_population
        else []
    )
    combined = evaluation_history + final_population
    front = extract_feasible_front(combined)
    return {
        "summary": summarize_method("NSGA-II", combined, front, evaluations=len(evaluation_history)),
        "pareto_front": front,
        "evaluation_history": evaluation_history,
        "final_population": final_population,
        "evaluations": len(evaluation_history),
        "algorithm_parameters": {
            "population_size": int(population_size),
            "generations": int(generations),
            "seed": int(seed),
            "sampling": "FloatRandomSampling",
            "crossover": "SBX",
            "crossover_probability": float(crossover_probability),
            "crossover_eta": float(crossover_eta),
            "mutation": "PM",
            "mutation_probability": float(mutation_probability),
            "mutation_eta": float(mutation_eta),
            "final_population_reevaluated": bool(collect_final_population),
            "objective_space": (
                "normalized_ld_quality_and_area_quality"
                if normalized_objectives
                else "raw_ld_and_q_area"
            ),
        },
    }


def run_moead(
    env,
    population_size: int,
    generations: int,
    seed: int,
    verbose: bool = True,
    collect_final_population: bool = True,
    normalized_objectives: bool = False,
) -> Dict:
    ElementwiseProblem, _, MOEAD, minimize, get_termination, get_reference_directions, _, _, _ = require_pymoo()
    # pymoo's MOEA/D implementation does not accept constrained problems in
    # several released versions, so enforce feasibility through a large
    # objective penalty while keeping the final feasible-front extraction.
    runner = PymooAirfoilRunner(
        env,
        "MOEA/D",
        ElementwiseProblem,
        constrained=False,
        normalized_objectives=normalized_objectives,
    )
    ref_dirs = get_reference_directions("das-dennis", 2, n_partitions=max(1, int(population_size) - 1))
    algorithm = MOEAD(ref_dirs=ref_dirs, n_neighbors=min(15, max(1, len(ref_dirs) - 1)), prob_neighbor_mating=0.7)
    result = minimize(
        runner.problem,
        algorithm,
        get_termination("n_gen", int(generations)),
        seed=int(seed),
        verbose=bool(verbose),
    )
    evaluation_history = annotate_evaluation_history(runner.records, "MOEA/D")
    final_population = (
        annotate_final_population(runner.collect_result_records(result), "MOEA/D")
        if collect_final_population
        else []
    )
    combined = evaluation_history + final_population
    front = extract_feasible_front(combined)
    return {
        "summary": summarize_method("MOEA/D", combined, front, evaluations=len(evaluation_history)),
        "pareto_front": front,
        "evaluation_history": evaluation_history,
        "final_population": final_population,
        "evaluations": len(evaluation_history),
        "algorithm_parameters": {
            "population_size": int(population_size),
            "generations": int(generations),
            "seed": int(seed),
            "reference_directions": "das-dennis",
            "reference_direction_partitions": max(1, int(population_size) - 1),
            "n_neighbors": min(15, max(1, len(ref_dirs) - 1)),
            "prob_neighbor_mating": 0.7,
            "constraint_handling": "objective_penalty_1e3",
            "final_population_reevaluated": bool(collect_final_population),
            "objective_space": (
                "normalized_ld_quality_and_area_quality"
                if normalized_objectives
                else "raw_ld_and_q_area"
            ),
        },
    }


def load_film_ppo_summary(results_dir: Path) -> Optional[Dict]:
    path = results_dir / "best_design_summary.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        design = json.load(f)
    method = "FiLM-PPO"
    return {
        "method": method,
        "best_ld": safe_float(design.get("ld_mean")),
        "q_area": safe_float(design.get("q_area")),
        "cl": safe_float(design.get("cl_cruise")),
        "target_cl": safe_float(design.get("target_cl")),
        "cl_error_rel": safe_float(design.get("cl_error_rel")),
        "cl_error_abs": abs(safe_float(design.get("cl_error_rel"))),
        "area": safe_float(design.get("area")),
        "feasible": bool(design.get("is_engineering_feasible", design.get("is_feasible", True))),
        "feasible_rate": None,
        "pareto_size": None,
        "function_evaluations": None,
        "best_design": {
            **design,
            "method": method,
            "is_feasible": bool(design.get("is_engineering_feasible", design.get("is_feasible", True))),
        },
    }


def load_film_ppo_front(results_dir: Path) -> List[Dict]:
    path = results_dir / "pareto_front.json"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    out = []
    for row in rows:
        if isinstance(row, dict):
            out.append({**row, "method": "FiLM-PPO"})
    return out


def save_pareto_csv(path: Path, method_outputs: Dict[str, Dict], film_front: Sequence[Dict]):
    fieldnames = [
        "method",
        "ld_mean",
        "q_area",
        "cl_cruise",
        "target_cl",
        "cl_error_rel",
        "area",
        "constraint_violation",
        "is_feasible",
        "params",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for method, output in method_outputs.items():
            for row in output.get("pareto_front", []):
                item = {key: row.get(key) for key in fieldnames}
                item["method"] = method
                if isinstance(item.get("params"), list):
                    item["params"] = json.dumps(item["params"])
                writer.writerow(item)
        for row in film_front:
            item = {key: row.get(key) for key in fieldnames}
            item["method"] = "FiLM-PPO"
            if isinstance(item.get("params"), list):
                item["params"] = json.dumps(item["params"])
            writer.writerow(item)


def save_history_csv(path: Path, method_outputs: Dict[str, Dict]):
    fieldnames = [
        "method",
        "eval_index",
        "function_evaluation",
        "history_source",
        "ld_mean",
        "q_area",
        "cl_cruise",
        "target_cl",
        "cl_error_rel",
        "cl_error_percent",
        "area",
        "area_min",
        "area_max",
        "constraint_violation",
        "cl_constraint_violation",
        "area_constraint_violation",
        "is_feasible",
        "is_cl_feasible",
        "is_area_feasible",
        "is_engineering_feasible",
        "design_score",
        "params",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for method, output in method_outputs.items():
            for row in output.get("evaluation_history", []):
                item = {key: row.get(key) for key in fieldnames}
                item["method"] = method
                item["cl_error_percent"] = abs(safe_float(row.get("cl_error_rel"))) * 100.0
                item["design_score"] = selection_design_score(row)
                if isinstance(item.get("params"), list):
                    item["params"] = json.dumps(item["params"])
                writer.writerow(item)


def save_method_table_csv(path: Path, summaries: Sequence[Dict]):
    fieldnames = ["method", "cl", "target_cl", "cl_error_percent", "ld", "q_area", "area", "feasible_rate"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summaries:
            writer.writerow(
                {
                    "method": row.get("method"),
                    "cl": row.get("cl"),
                    "target_cl": row.get("target_cl"),
                    "cl_error_percent": abs(safe_float(row.get("cl_error_rel"))) * 100.0,
                    "ld": row.get("best_ld"),
                    "q_area": row.get("q_area"),
                    "area": row.get("area"),
                    "feasible_rate": row.get("feasible_rate"),
                }
            )


def main():
    parser = argparse.ArgumentParser(description="Run baseline, Sobol, NSGA-II, and MOEA/D comparisons.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--sobol-evaluations", type=int, default=8192)
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--crossover-probability", type=float, default=0.9)
    parser.add_argument("--crossover-eta", type=float, default=15.0)
    parser.add_argument("--mutation-probability", type=float, default=None)
    parser.add_argument("--mutation-eta", type=float, default=20.0)
    parser.add_argument(
        "--design-score-quality-floor",
        type=float,
        default=0.50,
        help="Must match the FiLM-PPO reward configuration being compared.",
    )
    parser.add_argument(
        "--reward-mode",
        choices=["weighted-sum", "tchebycheff"],
        default="weighted-sum",
        help="Must match the FiLM-PPO scalarization being compared.",
    )
    parser.add_argument(
        "--cl-gate-power",
        type=float,
        default=2.0,
        help="Must match the FiLM-PPO CL gate (2.0 legacy; 1.0 v6A).",
    )
    parser.add_argument(
        "--constraint-combination",
        choices=["multiplicative", "additive"],
        default="multiplicative",
        help="Must match the FiLM-PPO constraint combination.",
    )
    parser.add_argument("--cl-violation-penalty", type=float, default=25.0)
    parser.add_argument("--area-violation-penalty", type=float, default=25.0)
    parser.add_argument(
        "--methods",
        nargs="*",
        default=["baseline", "sobol", "nsga2", "moead"],
        choices=["baseline", "sobol", "nsga2", "moead"],
        help="Traditional methods to run. FiLM-PPO is loaded from saved RL results automatically.",
    )
    args = parser.parse_args()
    if not 0.0 <= args.design_score_quality_floor <= 1.0:
        raise ValueError("--design-score-quality-floor must be in [0, 1].")
    if not np.isfinite(args.cl_gate_power) or args.cl_gate_power <= 0.0:
        raise ValueError("--cl-gate-power must be finite and positive.")
    if not np.isfinite(args.cl_violation_penalty) or args.cl_violation_penalty < 0.0:
        raise ValueError("--cl-violation-penalty must be finite and non-negative.")
    if not np.isfinite(args.area_violation_penalty) or args.area_violation_penalty < 0.0:
        raise ValueError("--area-violation-penalty must be finite and non-negative.")

    results_dir = (PROJECT_ROOT / args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    bootstrap_env = make_env(
        condition_pool=None,
        sample_condition_on_reset=False,
        training=False,
        reward_mode=str(args.reward_mode),
        design_score_quality_floor=float(args.design_score_quality_floor),
        cl_gate_power=float(args.cl_gate_power),
        constraint_combination=str(args.constraint_combination),
        cl_violation_penalty=float(args.cl_violation_penalty),
        area_violation_penalty=float(args.area_violation_penalty),
    )
    condition = default_condition(float(bootstrap_env.baseline_cl))

    method_outputs: Dict[str, Dict] = {}
    for method_key in args.methods:
        env = make_env(
            condition_pool=[condition],
            sample_condition_on_reset=False,
            training=False,
            reward_mode=str(args.reward_mode),
            design_score_quality_floor=float(args.design_score_quality_floor),
            cl_gate_power=float(args.cl_gate_power),
            constraint_combination=str(args.constraint_combination),
            cl_violation_penalty=float(args.cl_violation_penalty),
            area_violation_penalty=float(args.area_violation_penalty),
        )
        env.set_condition(condition)
        if method_key == "baseline":
            print("\n[run] Baseline airfoil")
            method_outputs["Baseline airfoil"] = run_baseline_airfoil(env)
        elif method_key == "sobol":
            print("\n[run] Sobol search")
            method_outputs["Sobol"] = run_sobol(env, args.sobol_evaluations, args.seed)
        elif method_key == "nsga2":
            print("\n[run] NSGA-II")
            method_outputs["NSGA-II"] = run_nsga2(
                env,
                args.population_size,
                args.generations,
                args.seed,
                crossover_probability=args.crossover_probability,
                crossover_eta=args.crossover_eta,
                mutation_probability=args.mutation_probability,
                mutation_eta=args.mutation_eta,
            )
        elif method_key == "moead":
            print("\n[run] MOEA/D")
            method_outputs["MOEA/D"] = run_moead(env, args.population_size, args.generations, args.seed)

    summaries = [output["summary"] for output in method_outputs.values()]
    film_summary = load_film_ppo_summary(results_dir)
    if film_summary:
        summaries.append(film_summary)

    film_front = load_film_ppo_front(results_dir)
    output = {
        "condition": asdict(condition),
        "settings": {
            "sobol_evaluations": int(args.sobol_evaluations),
            "population_size": int(args.population_size),
            "generations": int(args.generations),
            "seed": int(args.seed),
            "reward_mode": str(args.reward_mode),
            "design_score_quality_floor": float(args.design_score_quality_floor),
            "cl_gate_power": float(args.cl_gate_power),
            "constraint_combination": str(args.constraint_combination),
            "cl_violation_penalty": float(args.cl_violation_penalty),
            "area_violation_penalty": float(args.area_violation_penalty),
        },
        "methods": summaries,
        "traditional_outputs": method_outputs,
        "film_ppo_pareto_front": film_front,
    }

    with open(results_dir / "traditional_baselines.json", "w", encoding="utf-8") as f:
        json.dump(to_serializable(output), f, ensure_ascii=False, indent=2)

    with open(results_dir / "method_comparison.json", "w", encoding="utf-8") as f:
        json.dump(to_serializable(summaries), f, ensure_ascii=False, indent=2)

    save_method_table_csv(results_dir / "method_comparison_table.csv", summaries)
    save_pareto_csv(results_dir / "traditional_baselines_pareto.csv", method_outputs, film_front)
    save_history_csv(results_dir / "traditional_baselines_history.csv", method_outputs)

    print("\n========== Method Comparison Summary ==========")
    print(json.dumps(to_serializable(summaries), ensure_ascii=False, indent=2))
    print(f"Saved: {results_dir / 'traditional_baselines.json'}")
    print(f"Saved: {results_dir / 'traditional_baselines_pareto.csv'}")
    print(f"Saved: {results_dir / 'traditional_baselines_history.csv'}")
    print(f"Saved: {results_dir / 'method_comparison.json'}")
    print(f"Saved: {results_dir / 'method_comparison_table.csv'}")


if __name__ == "__main__":
    main()
