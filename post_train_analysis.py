import argparse
import json
import os
import csv
import math
from dataclasses import asdict
from typing import Dict, List, Sequence


FIG11_ADAPTED_WEIGHT_SCAN_WEIGHTS = tuple(round(0.30 + 0.05 * i, 2) for i in range(13))
STAGES = (
    "single validation",
    "condition evaluation",
    "few-shot benchmark",
    "weight-scan pareto",
    "figures and summaries",
)
STAGE_ALIASES = {
    **{stage: stage for stage in STAGES},
    **{stage.replace(" ", "-"): stage for stage in STAGES},
    "all": "all",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run post-training analysis stages for the conditional FiLM-PPO airfoil optimizer."
    )
    parser.add_argument(
        "--stage",
        action="append",
        metavar="NAME",
        help=(
            "Run only a selected stage. Can be repeated. "
            "Use quoted names such as 'weight-scan pareto' or aliases such as weight-scan-pareto. "
            "Default: all stages."
        ),
    )
    parser.add_argument(
        "--list-stages",
        action="store_true",
        help="List valid stage names and aliases, then exit.",
    )
    parser.add_argument(
        "--model-path",
        default="models/reviewer_revision_v9_markov_fix/seed_0/checkpoints/ppo_airfoil_conditional_film_300000_steps.zip",
        help="Trusted FiLM-PPO checkpoint to analyse.",
    )
    parser.add_argument(
        "--training-history",
        default="results/reviewer_revision_v9_markov_fix/seed_0/training_history.json",
        help="Training history for the same run.",
    )
    return parser.parse_args()


def selected_stages(stage_args: Sequence[str] | None) -> List[str]:
    if not stage_args or any(str(item).lower() == "all" for item in stage_args):
        return list(STAGES)

    requested = set()
    for raw_name in stage_args:
        normalized = STAGE_ALIASES.get(str(raw_name).strip().lower())
        if normalized is None:
            valid = ", ".join([*STAGES, *(stage.replace(" ", "-") for stage in STAGES), "all"])
            raise SystemExit(f"Unknown stage '{raw_name}'. Valid stages/aliases: {valid}")
        requested.add(normalized)
    return [stage for stage in STAGES if stage in requested]


def print_stage_list() -> None:
    print("Available stages:")
    for stage in STAGES:
        print(f"  {stage}  (alias: {stage.replace(' ', '-')})")


import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from src.optimization.sb3_checkpoint import load_ppo_checkpoint

from train_rl import (
    FEW_SHOT_DEFAULT_ADAPTATION_STEPS,
    FEW_SHOT_DEFAULT_EVAL_ROLLOUTS,
    build_default_condition_pool,
    build_film_policy_kwargs,
    build_meta_test_conditions,
    cst_weights_to_airfoil_closed_coords,
    evaluate_policy_once,
    evaluate_policy_on_condition_set,
    get_design_score_at_reset,
    make_env,
    plot_airfoil_geometry_comparison,
    plot_eval_diagnostic_publication,
    plot_pareto_ld_q_area,
    plot_single_history_publication,
    progress_iter,
    run_few_shot_adaptation_benchmark,
    save_publication_figure,
    select_default_eval_condition,
    to_serializable,
)
from src.optimization.multi_objective_env import EpisodeCondition


def load_training_history(path: str = "results/training_history.json"):
    if not os.path.exists(path):
        return {"episode_rewards": [], "episode_lengths": [], "eval_history": []}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_serializable(data), f, ensure_ascii=False, indent=2)


def safe_float(value, default=float("nan")) -> float:
    try:
        out = float(value)
        return out if out == out else default
    except (TypeError, ValueError):
        return default


def dominates(a: Dict, b: Dict) -> bool:
    """Return True when a dominates b in the maximized (L/D, q_area) space."""
    a_ld = safe_float(a.get("ld_mean"))
    a_area = safe_float(a.get("q_area"))
    b_ld = safe_float(b.get("ld_mean"))
    b_area = safe_float(b.get("q_area"))
    return (
        a_ld >= b_ld
        and a_area >= b_area
        and (a_ld > b_ld or a_area > b_area)
    )


def extract_nondominated_front(records: Sequence[Dict]) -> List[Dict]:
    feasible = [
        row for row in records
        if bool(
            row.get(
                "is_engineering_feasible",
                row.get("is_feasible_gate", row.get("is_feasible", False)),
            )
        )
    ]
    front = []
    for row in feasible:
        if not any(other is not row and dominates(other, row) for other in feasible):
            front.append(row)
    return sorted(front, key=lambda x: (safe_float(x.get("ld_mean")), safe_float(x.get("q_area"))))


def objective_point(row: Dict) -> tuple[float, float]:
    return safe_float(row.get("ld_mean")), safe_float(row.get("q_area"))


def is_finite_point(point: tuple[float, float]) -> bool:
    return math.isfinite(point[0]) and math.isfinite(point[1])


def tuple_dominates(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return (
        a[0] >= b[0]
        and a[1] >= b[1]
        and (a[0] > b[0] or a[1] > b[1])
    )


def unique_objective_points(records: Sequence[Dict]) -> List[tuple[float, float]]:
    points = []
    seen = set()
    for row in records:
        point = objective_point(row)
        if not is_finite_point(point):
            continue
        key = (round(point[0], 10), round(point[1], 10))
        if key in seen:
            continue
        seen.add(key)
        points.append(point)
    return points


def nondominated_points(points: Sequence[tuple[float, float]]) -> List[tuple[float, float]]:
    finite = [point for point in points if is_finite_point(point)]
    front = [
        point
        for point in finite
        if not any(other is not point and tuple_dominates(other, point) for other in finite)
    ]
    unique = []
    seen = set()
    for point in sorted(front, key=lambda p: (p[0], p[1])):
        key = (round(point[0], 10), round(point[1], 10))
        if key not in seen:
            seen.add(key)
            unique.append(point)
    return unique


def hypervolume_2d(points: Sequence[tuple[float, float]], reference: tuple[float, float]) -> float:
    front = [
        point for point in nondominated_points(points)
        if point[0] > reference[0] and point[1] > reference[1]
    ]
    hv = 0.0
    previous_ld = float(reference[0])
    for ld_value, q_area in sorted(front, key=lambda p: p[0]):
        width = max(0.0, ld_value - previous_ld)
        height = max(0.0, q_area - reference[1])
        hv += width * height
        previous_ld = max(previous_ld, ld_value)
    return float(hv)


def coverage_rate(source: Sequence[tuple[float, float]], target: Sequence[tuple[float, float]]) -> float:
    source_points = unique_objective_points([{"ld_mean": p[0], "q_area": p[1]} for p in source])
    target_points = unique_objective_points([{"ld_mean": p[0], "q_area": p[1]} for p in target])
    if not target_points:
        return 0.0
    dominated = sum(any(tuple_dominates(src, tgt) for src in source_points) for tgt in target_points)
    return float(dominated / len(target_points))


def combined_front_contribution(method_fronts: Dict[str, Sequence[Dict]]) -> Dict[str, int]:
    labelled = []
    for method, rows in method_fronts.items():
        for row in rows:
            point = objective_point(row)
            if is_finite_point(point):
                labelled.append({"method": method, "ld_mean": point[0], "q_area": point[1]})

    combined = extract_nondominated_front([
        {**row, "is_feasible_gate": True, "is_area_feasible": True, "is_engineering_feasible": True}
        for row in labelled
    ])
    counts = {method: 0 for method in method_fronts}
    for row in combined:
        counts[row["method"]] = counts.get(row["method"], 0) + 1
    return counts


def min_margin_reference(method_points: Dict[str, List[tuple[float, float]]]) -> Dict[str, float]:
    all_points = [point for points in method_points.values() for point in points if is_finite_point(point)]
    if not all_points:
        return {"ld_mean": 0.0, "q_area": 0.0}
    ld_values = [point[0] for point in all_points]
    q_values = [point[1] for point in all_points]
    ld_span = max(ld_values) - min(ld_values)
    q_span = max(q_values) - min(q_values)
    return {
        "ld_mean": float(min(ld_values) - max(1e-6, 0.02 * ld_span)),
        "q_area": float(min(q_values) - max(1e-6, 0.02 * q_span)),
    }


def build_pareto_quality_report(method_fronts: Dict[str, Sequence[Dict]], baseline_point: Dict) -> Dict:
    method_points = {
        method: unique_objective_points(rows)
        for method, rows in method_fronts.items()
    }
    reference_points = {
        "baseline": {
            "ld_mean": safe_float(baseline_point.get("ld_mean")),
            "q_area": safe_float(baseline_point.get("q_area")),
        },
        "min_margin": min_margin_reference(method_points),
    }
    contribution = combined_front_contribution(method_fronts)
    nsga_points = method_points.get("NSGA-II", [])

    methods = []
    for method, points in method_points.items():
        hv_by_reference = {}
        for ref_name, ref in reference_points.items():
            reference = (safe_float(ref.get("ld_mean")), safe_float(ref.get("q_area")))
            hv_by_reference[ref_name] = hypervolume_2d(points, reference)

        methods.append(
            {
                "method": method,
                "point_count": int(len(points)),
                "hypervolume": hv_by_reference,
                "coverage_of_nsga2": coverage_rate(points, nsga_points) if method != "NSGA-II" else None,
                "covered_by_nsga2": coverage_rate(nsga_points, points) if method != "NSGA-II" else None,
                "combined_front_points": int(contribution.get(method, 0)),
            }
        )

    nsga_hv = next((row["hypervolume"]["baseline"] for row in methods if row["method"] == "NSGA-II"), 0.0)
    if nsga_hv > 0:
        for row in methods:
            row["hypervolume_baseline_ratio_to_nsga2"] = float(row["hypervolume"]["baseline"] / nsga_hv)
    else:
        for row in methods:
            row["hypervolume_baseline_ratio_to_nsga2"] = None

    return {
        "objectives": ["ld_mean", "q_area"],
        "objective_sense": "maximize",
        "reference_points": reference_points,
        "methods": methods,
    }


def save_pareto_quality_csv(path: str, report: Dict):
    fieldnames = [
        "method",
        "point_count",
        "hv_baseline",
        "hv_min_margin",
        "hv_baseline_ratio_to_nsga2",
        "coverage_of_nsga2",
        "covered_by_nsga2",
        "combined_front_points",
    ]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in report.get("methods", []):
            writer.writerow(
                {
                    "method": row.get("method"),
                    "point_count": row.get("point_count"),
                    "hv_baseline": row.get("hypervolume", {}).get("baseline"),
                    "hv_min_margin": row.get("hypervolume", {}).get("min_margin"),
                    "hv_baseline_ratio_to_nsga2": row.get("hypervolume_baseline_ratio_to_nsga2"),
                    "coverage_of_nsga2": row.get("coverage_of_nsga2"),
                    "covered_by_nsga2": row.get("covered_by_nsga2"),
                    "combined_front_points": row.get("combined_front_points"),
                }
            )


def save_records_csv(path: str, rows: Sequence[Dict]):
    fieldnames = [
        "method",
        "source",
        "adaptation_protocol",
        "weight_index",
        "ld_weight",
        "area_weight",
        "condition_name",
        "target_cl",
        "ld_mean",
        "ld_normalized",
        "q_area",
        "area",
        "area_position",
        "area_distance_outside",
        "reward",
        "weighted_sum",
        "gate_total",
        "cl_error_rel",
        "is_feasible_gate",
        "is_area_feasible",
        "is_engineering_feasible",
        "adaptation_steps",
        "validation_score",
        "is_validation_best",
        "is_selected_checkpoint",
        "checkpoint_path",
        "params",
    ]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            if isinstance(out.get("params"), list):
                out["params"] = json.dumps(out["params"], ensure_ascii=False)
            writer.writerow(to_serializable(out))


def save_few_shot_episode_history_csv(path: str, benchmark: Dict):
    fieldnames = [
        "case",
        "condition_name",
        "target_cl",
        "ld_weight",
        "area_weight",
        "protocol",
        "restart_index",
        "restart_seed",
        "episode",
        "adaptation_steps",
        "total_timesteps",
        "reward",
        "length",
        "best_few_shot_steps",
        "selected_checkpoint_protocol",
        "selected_checkpoint_steps",
    ]
    rows = []
    for case_index, task in enumerate(benchmark.get("tasks", []), start=1):
        condition = task.get("condition", {})
        base = {
            "case": f"Case {case_index}",
            "condition_name": condition.get("name"),
            "target_cl": condition.get("target_cl"),
            "ld_weight": condition.get("ld_ratio"),
            "area_weight": condition.get("area"),
            "best_few_shot_steps": task.get("best_few_shot_steps"),
            "selected_checkpoint_protocol": task.get("selected_checkpoint_protocol"),
            "selected_checkpoint_steps": task.get("selected_checkpoint_steps"),
        }

        few_shot_history = task.get("few_shot_episode_history")
        if few_shot_history is None:
            few_shot_runs = task.get("few_shot", [])
            few_shot_history = []
            for run in few_shot_runs:
                few_shot_history.extend(run.get("increment_episode_history") or run.get("episode_history") or [])
        for item in few_shot_history:
            row = dict(base)
            row.update(
                {
                    "protocol": "few_shot",
                    "restart_index": item.get("restart_index"),
                    "restart_seed": item.get("restart_seed"),
                    "episode": item.get("episode"),
                    "adaptation_steps": item.get("adaptation_steps"),
                    "total_timesteps": item.get("total_timesteps"),
                    "reward": item.get("reward"),
                    "length": item.get("length"),
                }
            )
            rows.append(row)

        scratch = task.get("from_scratch", {})
        for item in scratch.get("episode_history", []):
            row = dict(base)
            row.update(
                {
                    "protocol": "from_scratch",
                    "restart_index": item.get("restart_index"),
                    "restart_seed": item.get("restart_seed"),
                    "episode": item.get("episode"),
                    "adaptation_steps": item.get("adaptation_steps"),
                    "total_timesteps": item.get("total_timesteps"),
                    "reward": item.get("reward"),
                    "length": item.get("length"),
                }
            )
            rows.append(row)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(to_serializable(row))


def make_weight_condition(base_condition: EpisodeCondition, weight_index: int, ld_weight: float) -> EpisodeCondition:
    ld_weight = float(ld_weight)
    area_weight = float(1.0 - ld_weight)
    return EpisodeCondition(
        target_cl=float(base_condition.target_cl),
        ld_ratio=ld_weight,
        area=area_weight,
        area_min_ratio=float(base_condition.area_min_ratio),
        area_max_ratio=float(base_condition.area_max_ratio),
        name=f"scan_w{weight_index:02d}_ld{ld_weight:.2f}_area{area_weight:.2f}",
    )


def collect_design_record(
    item: Dict,
    condition: EpisodeCondition,
    weight_index: int,
    source: str,
) -> Dict:
    condition_dict = asdict(condition)
    return {
        "method": "RL weight-scan",
        "source": source,
        "weight_index": int(weight_index),
        "condition": condition_dict,
        "condition_name": condition.name,
        "target_cl": float(condition.target_cl),
        "ld_weight": float(condition.ld_ratio),
        "area_weight": float(condition.area),
        "ld_mean": safe_float(item.get("ld_mean")),
        "ld_normalized": safe_float(item.get("ld_normalized")),
        "q_area": safe_float(item.get("q_area")),
        "area": safe_float(item.get("area")),
        "area_position": safe_float(item.get("area_position")),
        "area_distance_outside": safe_float(item.get("area_distance_outside")),
        "reward": safe_float(item.get("reward")),
        "weighted_sum": safe_float(item.get("weighted_sum")),
        "gate_total": safe_float(item.get("gate_total")),
        "gate_cl": safe_float(item.get("gate_cl")),
        "cl_error_rel": safe_float(item.get("cl_error_rel")),
        "is_feasible_gate": bool(item.get("is_feasible_gate", False)),
        "is_area_feasible": bool(item.get("is_area_feasible", False)),
        "is_engineering_feasible": bool(item.get("is_engineering_feasible", False)),
        "params": item.get("params"),
    }


def best_design_from_eval_result(result: Dict) -> Dict:
    if not isinstance(result, dict):
        return {}
    if "ld_mean" in result and "q_area" in result:
        return result
    for key in ("best_feasible_design", "best_reward_design", "reported_best_design", "final_objectives"):
        design = result.get(key)
        if isinstance(design, dict) and design:
            return design
    return {}


def collect_adaptation_checkpoint_record(
    run: Dict,
    condition: EpisodeCondition,
    weight_index: int,
    source: str,
) -> Dict | None:
    result = (run or {}).get("result") or {}
    design = best_design_from_eval_result(result)
    if not design:
        return None

    record = collect_design_record(design, condition, weight_index, source)
    protocol = str((run or {}).get("protocol", "few_shot"))
    record.update(
        {
            "method": "Few-shot adapted RL",
            "adaptation_protocol": protocol,
            "adaptation_steps": int((run or {}).get("adaptation_steps", 0)),
            "validation_score": safe_float((run or {}).get("validation_score")),
            "is_validation_best": bool((run or {}).get("is_validation_best", False)),
            "is_selected_checkpoint": bool((run or {}).get("is_selected_checkpoint", False)),
            "checkpoint_path": (run or {}).get("checkpoint_path"),
        }
    )
    return record


def run_weight_scan_pareto(
    model: PPO,
    base_condition: EpisodeCondition,
    weights: Sequence[float] | None = None,
    stochastic_rollouts_per_weight: int = 30,
) -> Dict:
    if weights is None:
        weights = [i / 10.0 for i in range(11)]

    env = make_env(condition_pool=[], sample_condition_on_reset=False, training=False)
    candidates: List[Dict] = []

    for weight_index, ld_weight in enumerate(progress_iter(weights, total=len(weights), desc="RL weight scan")):
        condition = make_weight_condition(base_condition, weight_index, ld_weight)

        deterministic_result = evaluate_policy_once(
            model,
            env,
            deterministic=True,
            reset_options={"condition": asdict(condition), "random_start": False},
        )
        for step_item in deterministic_result.get("trajectory", []):
            candidates.append(collect_design_record(step_item, condition, weight_index, "deterministic_trajectory"))
        if deterministic_result.get("reported_best_design"):
            candidates.append(
                collect_design_record(
                    deterministic_result["reported_best_design"],
                    condition,
                    weight_index,
                    "deterministic_reported_best",
                )
            )

        for rollout_id in progress_iter(
            range(stochastic_rollouts_per_weight),
            total=stochastic_rollouts_per_weight,
            desc=f"Stochastic {condition.name}",
            leave=False,
        ):
            result = evaluate_policy_once(
                model,
                env,
                deterministic=False,
                reset_options={"condition": asdict(condition), "random_start": False},
            )
            for step_item in result.get("trajectory", []):
                record = collect_design_record(step_item, condition, weight_index, f"stochastic_trajectory_{rollout_id:03d}")
                candidates.append(record)
            if result.get("reported_best_design"):
                candidates.append(
                    collect_design_record(
                        result["reported_best_design"],
                        condition,
                        weight_index,
                        f"stochastic_reported_best_{rollout_id:03d}",
                    )
                )

    front = extract_nondominated_front(candidates)
    return {
        "base_condition": asdict(base_condition),
        "weights": [float(x) for x in weights],
        "stochastic_rollouts_per_weight": int(stochastic_rollouts_per_weight),
        "candidate_count": int(len(candidates)),
        "feasible_candidate_count": int(sum(1 for row in candidates if row.get("is_engineering_feasible"))),
        "pareto_front_size": int(len(front)),
        "candidates": candidates,
        "pareto_front": front,
    }


def run_few_shot_adapted_pareto(
    pretrained_model_path: str,
    pretrained_model: PPO,
    base_condition: EpisodeCondition,
    film_policy_kwargs: Dict,
    weights: Sequence[float] | None = None,
    adaptation_steps: Sequence[int] = FEW_SHOT_DEFAULT_ADAPTATION_STEPS,
) -> Dict:
    if weights is None:
        weights = FIG11_ADAPTED_WEIGHT_SCAN_WEIGHTS

    weight_conditions = [
        make_weight_condition(base_condition, weight_index, ld_weight)
        for weight_index, ld_weight in enumerate(weights)
    ]
    benchmark = run_few_shot_adaptation_benchmark(
        pretrained_model_path=pretrained_model_path,
        pretrained_model=pretrained_model,
        test_conditions=weight_conditions,
        film_policy_kwargs=film_policy_kwargs,
        adaptation_steps=adaptation_steps,
        scratch_steps=0,
        checkpoint_dir="models/few_shot_pareto_best",
        include_from_scratch=False,
    )

    checkpoint_candidates: List[Dict] = []
    selected_candidates: List[Dict] = []
    for weight_index, (condition, task) in enumerate(zip(weight_conditions, benchmark["tasks"])):
        zero_run = task.get("zero_shot_candidate") or {
            "protocol": "zero_shot",
            "adaptation_steps": 0,
            "result": task.get("zero_shot"),
            "validation_score": task.get("zero_shot_validation_score"),
        }
        zero_record = collect_adaptation_checkpoint_record(
            zero_run,
            condition,
            weight_index,
            "zero_shot_step_0000",
        )
        if zero_record:
            zero_record["checkpoint_path"] = zero_record.get("checkpoint_path") or task.get("selected_checkpoint_path")
            checkpoint_candidates.append(zero_record)

        for run in task.get("few_shot", []):
            steps = int(run.get("adaptation_steps", 0))
            record = collect_adaptation_checkpoint_record(
                run,
                condition,
                weight_index,
                f"few_shot_step_{steps:04d}",
            )
            if record:
                checkpoint_candidates.append(record)

        selected_run = task.get("selected_checkpoint") or task.get("best_few_shot")
        selected_record = collect_adaptation_checkpoint_record(
            selected_run or {},
            condition,
            weight_index,
            "validation_selected_checkpoint",
        )
        if selected_record:
            selected_record.update(
                {
                    "is_validation_best": True,
                    "is_selected_checkpoint": True,
                    "checkpoint_path": task.get("selected_checkpoint_path") or (selected_run or {}).get("checkpoint_path"),
                }
            )
            selected_candidates.append(selected_record)

    front = extract_nondominated_front(checkpoint_candidates)
    return {
        "protocol": "few_shot_adapted_weight_scan_all_evaluated_checkpoints",
        "base_condition": asdict(base_condition),
        "weights": [float(x) for x in weights],
        "adaptation_steps": [int(x) for x in adaptation_steps],
        "benchmark": benchmark,
        "candidate_count": int(len(checkpoint_candidates)),
        "zero_shot_candidate_count": int(sum(1 for row in checkpoint_candidates if int(row.get("adaptation_steps", -1)) == 0)),
        "few_shot_checkpoint_candidate_count": int(sum(1 for row in checkpoint_candidates if int(row.get("adaptation_steps", 0)) > 0)),
        "selected_candidate_count": int(len(selected_candidates)),
        "feasible_candidate_count": int(
            sum(1 for row in checkpoint_candidates if row.get("is_engineering_feasible"))
        ),
        "pareto_front_size": int(len(front)),
        "candidates": checkpoint_candidates,
        "selected_candidates": selected_candidates,
        "pareto_front": front,
    }


def load_nsga2_front(path: str = "results/nsga2_pareto_front.csv") -> List[Dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "method": "NSGA-II",
                    "source": "nsga2_pareto_front_csv",
                    "ld_mean": safe_float(row.get("ld_mean")),
                    "q_area": safe_float(row.get("q_area")),
                    "cl_error_rel": safe_float(row.get("cl_error_rel")),
                    "is_feasible": str(row.get("is_feasible", "")).lower() in {"true", "1", "yes"},
                }
            )
    return extract_nondominated_front(rows)


def plot_rl_vs_nsga2_pareto(
    rl_front: Sequence[Dict],
    nsga2_front: Sequence[Dict],
    baseline_point: Dict,
    adapted_front: Sequence[Dict] | None = None,
):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    if rl_front:
        rl_sorted = sorted(rl_front, key=lambda p: safe_float(p.get("ld_mean")))
        ax.scatter(
            [safe_float(p.get("ld_mean")) for p in rl_sorted],
            [safe_float(p.get("q_area")) for p in rl_sorted],
            s=42,
            color="#1f77b4",
            alpha=0.85,
            label="RL weight-scan Pareto",
        )
        ax.plot(
            [safe_float(p.get("ld_mean")) for p in rl_sorted],
            [safe_float(p.get("q_area")) for p in rl_sorted],
            color="#1f77b4",
            linewidth=1.2,
            alpha=0.70,
        )

    if adapted_front:
        adapted_sorted = sorted(adapted_front, key=lambda p: safe_float(p.get("ld_mean")))
        ax.scatter(
            [safe_float(p.get("ld_mean")) for p in adapted_sorted],
            [safe_float(p.get("q_area")) for p in adapted_sorted],
            s=44,
            marker="^",
            color="#2ca02c",
            alpha=0.86,
            label="Few-shot adapted RL Pareto",
        )
        ax.plot(
            [safe_float(p.get("ld_mean")) for p in adapted_sorted],
            [safe_float(p.get("q_area")) for p in adapted_sorted],
            color="#2ca02c",
            linewidth=1.2,
            alpha=0.70,
        )

    if nsga2_front:
        nsga_sorted = sorted(nsga2_front, key=lambda p: safe_float(p.get("ld_mean")))
        ax.scatter(
            [safe_float(p.get("ld_mean")) for p in nsga_sorted],
            [safe_float(p.get("q_area")) for p in nsga_sorted],
            s=34,
            marker="s",
            color="#d62728",
            alpha=0.80,
            label="NSGA-II Pareto",
        )
        ax.plot(
            [safe_float(p.get("ld_mean")) for p in nsga_sorted],
            [safe_float(p.get("q_area")) for p in nsga_sorted],
            color="#d62728",
            linewidth=1.2,
            alpha=0.65,
        )

    if baseline_point:
        ax.scatter(
            [safe_float(baseline_point.get("ld_mean"))],
            [safe_float(baseline_point.get("q_area"))],
            marker="*",
            s=180,
            color="#DE8F05",
            edgecolor="black",
            linewidth=0.8,
            label="Baseline",
            zorder=5,
        )

    ax.set_xlabel(r"Lift-to-Drag Ratio $L/D$")
    ax.set_ylabel(r"Area Satisfaction Score $q_{area}$")
    ax.set_title("Pareto Front Comparison: RL, Adapted RL, and NSGA-II")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    plt.tight_layout()
    return fig


def main():
    args = parse_args()
    if args.list_stages:
        print_stage_list()
        return

    os.makedirs("results", exist_ok=True)

    model_path = args.model_path
    if not os.path.exists(model_path + ".zip") and not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Specify --model-path."
        )

    setup_env = make_env(sample_condition_on_reset=False, training=False)
    baseline_target_cl = float(setup_env.baseline_cl)
    condition_pool = build_default_condition_pool(baseline_target_cl)
    eval_condition = select_default_eval_condition(condition_pool, baseline_target_cl)
    meta_test_conditions = build_meta_test_conditions(baseline_target_cl)

    analysis_env = make_env(condition_pool=[eval_condition], sample_condition_on_reset=False, training=False)
    eval_env = make_env(condition_pool=[eval_condition], sample_condition_on_reset=False, training=False)
    film_policy_kwargs = build_film_policy_kwargs(analysis_env, features_dim=128, hidden_dim=128, pi_vf_hidden=(128, 128))
    model = load_ppo_checkpoint(model_path)

    stages = selected_stages(args.stage)
    stage_iter = progress_iter(stages, total=len(stages), desc="Post-training stages")

    for stage in stage_iter:
        if stage == "single validation":
            val_result = evaluate_policy_once(
                model,
                eval_env,
                deterministic=True,
                reset_options={"condition": asdict(eval_condition), "random_start": False},
            )
            dump_json("results/single_validation_result.json", val_result)
            dump_json("results/best_design_summary.json", val_result["reported_best_design"])

        elif stage == "condition evaluation":
            condition_eval = evaluate_policy_on_condition_set(
                model,
                condition_pool,
                repeats=1,
                eval_rollouts=FEW_SHOT_DEFAULT_EVAL_ROLLOUTS,
            )
            dump_json("results/conditional_policy_evaluation.json", condition_eval)

        elif stage == "few-shot benchmark":
            adaptation_benchmark = run_few_shot_adaptation_benchmark(
                pretrained_model_path=model_path,
                pretrained_model=model,
                test_conditions=meta_test_conditions,
                film_policy_kwargs=film_policy_kwargs,
                adaptation_steps=FEW_SHOT_DEFAULT_ADAPTATION_STEPS,
                scratch_steps=5000,
            )
            dump_json("results/few_shot_adaptation_benchmark.json", adaptation_benchmark)
            save_few_shot_episode_history_csv(
                "results/few_shot_adaptation_episode_history.csv",
                adaptation_benchmark,
            )

            first_task = adaptation_benchmark["tasks"][0]
            first_task_selected = (
                first_task.get("selected_checkpoint")
                or first_task.get("best_few_shot")
                or first_task["few_shot"][-1]
            )
            dump_json(
                "results/transfer_learning_result.json",
                {
                    "unseen_condition": first_task["condition"],
                    "transfer_timesteps": first_task_selected["adaptation_steps"],
                    "selected_protocol": first_task_selected.get("protocol", "few_shot"),
                    "selected_by": "zero_shot_or_few_shot_best_of_n_validation_score",
                    "selected_validation_score": first_task_selected.get("validation_score"),
                    "evaluation_protocol": adaptation_benchmark.get("evaluation_protocol"),
                    "few_shot_eval_rollouts": adaptation_benchmark.get("few_shot_eval_rollouts"),
                    "few_shot_validation_rollouts": adaptation_benchmark.get("few_shot_validation_rollouts"),
                    "selected_checkpoint": first_task.get("selected_checkpoint_path") or first_task_selected.get("checkpoint_path"),
                    "freeze_trainable_parameter_names": first_task["adapted_parameter_names"],
                    "freeze_frozen_parameter_count": first_task["frozen_parameter_count"],
                    "before_transfer": first_task["zero_shot"],
                    "after_transfer": first_task_selected["result"],
                },
            )

        elif stage == "weight-scan pareto":
            weight_scan = run_weight_scan_pareto(
                model,
                eval_condition,
                weights=[i / 10.0 for i in range(11)],
                stochastic_rollouts_per_weight=30,
            )
            rl_candidates = weight_scan["candidates"]
            rl_front = weight_scan["pareto_front"]
            nsga2_front = load_nsga2_front("results/nsga2_pareto_front.csv")

            adapted_scan = run_few_shot_adapted_pareto(
                pretrained_model_path=model_path,
                pretrained_model=model,
                base_condition=eval_condition,
                film_policy_kwargs=film_policy_kwargs,
                weights=FIG11_ADAPTED_WEIGHT_SCAN_WEIGHTS,
                adaptation_steps=FEW_SHOT_DEFAULT_ADAPTATION_STEPS,
            )
            adapted_candidates = adapted_scan["candidates"]
            adapted_front = adapted_scan["pareto_front"]
            hybrid_front = extract_nondominated_front(list(rl_front) + list(adapted_front))
            _, baseline_info = analysis_env.reset(options={"condition": asdict(eval_condition), "random_start": False})
            baseline_objectives = baseline_info["objectives"]
            baseline_point = {
                "ld_mean": float(analysis_env.baseline_ld),
                "q_area": float(baseline_objectives["q_area"]),
            }
            pareto_quality = build_pareto_quality_report(
                {
                    "Pure RL": rl_front,
                    "Few-shot adapted RL": adapted_front,
                    "Hybrid RL": hybrid_front,
                    "NSGA-II": nsga2_front,
                },
                baseline_point,
            )

            dump_json("results/rl_weight_scan_candidates.json", rl_candidates)
            dump_json("results/rl_weight_scan_pareto_front.json", rl_front)
            dump_json("results/rl_few_shot_adapted_weight_scan.json", adapted_scan)
            save_few_shot_episode_history_csv(
                "results/rl_few_shot_adapted_episode_history.csv",
                adapted_scan["benchmark"],
            )
            dump_json("results/rl_few_shot_adapted_candidates.json", adapted_candidates)
            dump_json("results/rl_few_shot_adapted_pareto_front.json", adapted_front)
            dump_json("results/rl_hybrid_pareto_front.json", hybrid_front)
            dump_json("results/pareto_quality_metrics.json", pareto_quality)
            dump_json("results/pareto_front.json", rl_front)
            save_records_csv("results/rl_weight_scan_candidates.csv", rl_candidates)
            save_records_csv("results/rl_weight_scan_pareto_front.csv", rl_front)
            save_records_csv("results/rl_few_shot_adapted_candidates.csv", adapted_candidates)
            save_records_csv("results/rl_few_shot_adapted_pareto_front.csv", adapted_front)
            save_records_csv("results/rl_hybrid_pareto_front.csv", hybrid_front)
            save_pareto_quality_csv("results/pareto_quality_metrics.csv", pareto_quality)
            save_records_csv("results/pareto_front.csv", rl_front)
            dump_json(
                "results/pareto_sampling_summary.json",
                {
                    "protocol": "rl_weight_scan_non_dominated_filter",
                    "base_condition": asdict(eval_condition),
                    "weight_count": len(weight_scan["weights"]),
                    "weights": weight_scan["weights"],
                    "stochastic_rollouts_per_weight": weight_scan["stochastic_rollouts_per_weight"],
                    "candidate_count": weight_scan["candidate_count"],
                    "feasible_candidate_count": weight_scan["feasible_candidate_count"],
                    "rl_pareto_front_size": weight_scan["pareto_front_size"],
                    "adapted_protocol": adapted_scan["protocol"],
                    "adapted_weights": list(adapted_scan["weights"]),
                    "adapted_candidate_count": adapted_scan["candidate_count"],
                    "adapted_zero_shot_candidate_count": adapted_scan.get("zero_shot_candidate_count"),
                    "adapted_few_shot_checkpoint_candidate_count": adapted_scan.get("few_shot_checkpoint_candidate_count"),
                    "adapted_selected_candidate_count": adapted_scan.get("selected_candidate_count"),
                    "adapted_feasible_candidate_count": adapted_scan["feasible_candidate_count"],
                    "adapted_pareto_front_size": adapted_scan["pareto_front_size"],
                    "adapted_checkpoint_dir": adapted_scan["benchmark"].get("checkpoint_dir"),
                    "hybrid_pareto_front_size": len(hybrid_front),
                    "nsga2_pareto_front_size": len(nsga2_front),
                    "nsga2_source": "results/nsga2_pareto_front.csv" if nsga2_front else None,
                    "pareto_quality_metrics": "results/pareto_quality_metrics.json",
                },
            )

        elif stage == "figures and summaries":
            history = load_training_history(args.training_history)
            rewards = history.get("episode_rewards", [])
            if rewards:
                fig_train = plot_single_history_publication(
                    values=rewards,
                    xlabel="Episode",
                    ylabel="Reward (Conditional L/D + Area)",
                    title="Conditional PPO + FiLM Training Progress",
                    moving_average_window=50 if len(rewards) >= 50 else None,
                    show_raw_label=True,
                )
                save_publication_figure(fig_train, "results/training_history", formats=["pdf", "png"])
                plt.close(fig_train)

            eval_history = history.get("eval_history", [])
            if eval_history:
                baseline_design_score = get_design_score_at_reset(analysis_env, eval_condition)
                fig_eval_diag = plot_eval_diagnostic_publication(
                    eval_history,
                    baseline_design_score=baseline_design_score,
                    title="Fixed-Condition Evaluation Score Gain",
                )
                save_publication_figure(fig_eval_diag, "results/training_diagnostic_eval", formats=["pdf", "png"])
                plt.close(fig_eval_diag)

            with open("results/single_validation_result.json", "r", encoding="utf-8") as f:
                val_result = json.load(f)
            best_design = val_result["reported_best_design"]
            trajectory = val_result["trajectory"]

            if trajectory:
                ld_vals = [step["ld_mean"] for step in trajectory]
                fig_traj = plot_single_history_publication(
                    values=ld_vals,
                    xlabel="Step",
                    ylabel=r"Lift-to-Drag Ratio $L/D$",
                    title="Optimization Trajectory",
                    baseline_value=float(analysis_env.baseline_ld),
                    baseline_label="Baseline (CST fit of NACA 2412)",
                    moving_average_window=None,
                    show_raw_label=False,
                )
                save_publication_figure(fig_traj, "results/optimization_trajectory", formats=["pdf", "png"])
                plt.close(fig_traj)

            if best_design is not None:
                baseline_coords = cst_weights_to_airfoil_closed_coords(
                    analysis_env.baseline[: analysis_env.n_weights],
                    analysis_env.baseline[analysis_env.n_weights :],
                )
                optimized_coords = cst_weights_to_airfoil_closed_coords(
                    best_design["upper_weights"],
                    best_design["lower_weights"],
                )
                fig_airfoil = plot_airfoil_geometry_comparison(baseline_coords, optimized_coords)
                save_publication_figure(fig_airfoil, "results/airfoil_comparison", formats=["pdf", "png"])
                plt.close(fig_airfoil)

            pareto_path = "results/pareto_front.json"
            if os.path.exists(pareto_path):
                with open(pareto_path, "r", encoding="utf-8") as f:
                    rl_front = json.load(f)
                if rl_front:
                    _, baseline_info = analysis_env.reset(options={"condition": asdict(eval_condition), "random_start": False})
                    baseline_objectives = baseline_info["objectives"]
                    baseline_point = {
                        "ld_mean": float(analysis_env.baseline_ld),
                        "q_area": float(baseline_objectives["q_area"]),
                        "gate_cl": 1.0,
                    }
                    nsga2_front = load_nsga2_front("results/nsga2_pareto_front.csv")
                    adapted_front = []
                    adapted_path = "results/rl_few_shot_adapted_pareto_front.json"
                    if os.path.exists(adapted_path):
                        with open(adapted_path, "r", encoding="utf-8") as f:
                            adapted_front = json.load(f)
                    fig_pareto = plot_rl_vs_nsga2_pareto(
                        rl_front,
                        nsga2_front,
                        baseline_point,
                        adapted_front=adapted_front,
                    )
                    save_publication_figure(fig_pareto, "results/pareto_front_rl_vs_nsga2", formats=["pdf", "png"])
                    plt.close(fig_pareto)

                    fig_pareto = plot_pareto_ld_q_area(rl_front, baseline_point)
                    save_publication_figure(fig_pareto, "results/pareto_front_ld_vs_q_area", formats=["pdf", "png"])
                    plt.close(fig_pareto)

                    if adapted_front:
                        fig_pareto = plot_pareto_ld_q_area(adapted_front, baseline_point)
                        save_publication_figure(fig_pareto, "results/pareto_front_adapted_ld_vs_q_area", formats=["pdf", "png"])
                        plt.close(fig_pareto)

    print("\n========== Post-Training Analysis Complete ==========")
    print("Validation, condition evaluation, adaptation benchmark, Pareto files, and figures saved under ./results")


if __name__ == "__main__":
    main()
