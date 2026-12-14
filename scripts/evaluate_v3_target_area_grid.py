"""Evaluate compatible v3--v7 checkpoints on a fixed preference diagnostic.

The default set contains 3 target-lift levels x 5 L/D weights x 3 target-area
levels = 45 predeclared conditions.  It is diagnostic, not the final blind
benchmark.  One deterministic rollout is used per condition and every
attempted condition stays in the denominator.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import evaluate_v2_pilot_grid as common
from src.optimization.multi_objective_env import (
    EpisodeCondition,
    canonical_reward_mode,
    quality_scalarization_components,
)
from src.optimization.sb3_checkpoint import load_ppo_checkpoint
from train_rl import evaluate_policy_once, make_env


CL_SCALES = (0.96, 1.00, 1.04)
DEFAULT_LD_WEIGHTS = (0.90, 0.70, 0.50, 0.30, 0.10)
AREA_RANGES = ((1.00, 1.02), (1.01, 1.03), (1.02, 1.04))
DEFAULT_CHECKPOINT_STEPS = (25000, 50000, 75000, 100000)


def diagnostic_conditions(
    baseline_cl: float,
    ld_weights: Sequence[float] = DEFAULT_LD_WEIGHTS,
) -> list[tuple[str, EpisodeCondition]]:
    conditions: list[tuple[str, EpisodeCondition]] = []
    for cl_scale in CL_SCALES:
        for ld_weight in ld_weights:
            area_weight = 1.0 - float(ld_weight)
            for area_min_ratio, area_max_ratio in AREA_RANGES:
                condition_id = (
                    f"cl{cl_scale:.2f}_w{ld_weight:.2f}_{area_weight:.2f}"
                    f"_a{area_min_ratio:.3f}_{area_max_ratio:.3f}"
                )
                conditions.append(
                    (
                        condition_id,
                        EpisodeCondition(
                            target_cl=float(baseline_cl * cl_scale),
                            ld_ratio=float(ld_weight),
                            area=float(area_weight),
                            area_min_ratio=float(area_min_ratio),
                            area_max_ratio=float(area_max_ratio),
                            name=condition_id,
                        ),
                    )
                )
    return conditions


def _correlation(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return float("nan")
    x_mean = sum(x) / len(x)
    y_mean = sum(y) / len(y)
    denominator = math.sqrt(
        sum((value - x_mean) ** 2 for value in x)
        * sum((value - y_mean) ** 2 for value in y)
    )
    if denominator <= 0.0:
        return 0.0
    return sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y)) / denominator


def _nondecreasing(values: Sequence[float], tolerance: float = 1e-12) -> bool:
    return all(right >= left - tolerance for left, right in zip(values, values[1:]))


def _cross_weight_score(
    candidate: Mapping[str, Any],
    ld_weight: float,
    quality_floor: float,
    reward_mode: str,
    constraint_combination: str = "multiplicative",
    cl_violation_penalty: float = 25.0,
    area_violation_penalty: float = 25.0,
    cl_tolerance_rel: float = 0.02,
) -> float:
    ld_quality = common.finite_float(candidate.get("ld_quality"))
    area_quality = common.finite_float(candidate.get("area_quality"))
    if not all(math.isfinite(value) for value in (ld_quality, area_quality)):
        return -float("inf")
    scalarization = quality_scalarization_components(
        ld_quality=ld_quality,
        area_quality=area_quality,
        ld_weight=float(ld_weight),
        area_weight=1.0 - float(ld_weight),
        reward_mode=reward_mode,
    )
    scalarized_quality = float(scalarization["scalarized_quality"])
    base_score = 50.0 * (
        float(quality_floor) + (1.0 - float(quality_floor)) * scalarized_quality
    )
    if str(constraint_combination) == "additive":
        cl_error_rel = common.finite_float(candidate.get("cl_error_rel"))
        area_target_error = common.finite_float(candidate.get("area_target_error_normalized"))
        if not all(math.isfinite(value) for value in (cl_error_rel, area_target_error)):
            return -float("inf")
        cl_violation_normalized = max(
            0.0,
            abs(cl_error_rel) / max(float(cl_tolerance_rel), 1e-12) - 1.0,
        )
        area_violation_normalized = max(0.0, abs(area_target_error) - 1.0)
        raw_score = float(
            base_score
            - float(cl_violation_penalty) * cl_violation_normalized
            - float(area_violation_penalty) * area_violation_normalized
        )
        return max(raw_score, -50.0 + 1e-8)
    gate_total = common.finite_float(candidate.get("gate_total"))
    if not math.isfinite(gate_total):
        return -float("inf")
    return float(base_score * gate_total)


def preference_response(
    rows: Sequence[Mapping[str, Any]],
    quality_floor: float = 0.50,
    reward_mode: str = "weighted-sum",
    constraint_combination: str = "multiplicative",
    cl_violation_penalty: float = 25.0,
    area_violation_penalty: float = 25.0,
    expected_endpoint_weights: tuple[float, float] | None = (0.10, 0.90),
) -> dict[str, Any]:
    """Report monotonicity, correlations, and cross-weight regret.

    The fixed-grid diagnostic retains its historical 0.10/0.90 endpoint
    check.  A frozen continuous paired design can pass ``None`` to treat the
    smallest and largest predeclared weights in each group as its endpoints.
    """

    groups: dict[tuple[int, float, float], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (
            int(row["checkpoint_timestep"]),
            round(float(row["cl_scale"]), 8),
            round(float(row["area_target_ratio"]), 8),
        )
        groups.setdefault(key, []).append(row)

    details: list[dict[str, Any]] = []
    for (timestep, cl_scale, area_target_ratio), members in sorted(groups.items()):
        ordered = sorted(members, key=lambda row: float(row["ld_weight"]))
        weights = [float(row["ld_weight"]) for row in ordered]
        ld_values = [common.finite_float(row.get("ld")) for row in ordered]
        area_errors = [
            common.finite_float(row.get("abs_area_target_error_normalized"))
            for row in ordered
        ]
        finite_response = all(
            math.isfinite(value) for value in [*weights, *ld_values, *area_errors]
        )
        endpoint_ready = bool(finite_response and len(weights) >= 2)
        if endpoint_ready and expected_endpoint_weights is not None:
            endpoint_ready = bool(
                abs(weights[0] - float(expected_endpoint_weights[0])) <= 1e-8
                and abs(weights[-1] - float(expected_endpoint_weights[1])) <= 1e-8
            )
        ld_delta = ld_values[-1] - ld_values[0] if endpoint_ready else float("nan")
        area_error_delta = area_errors[-1] - area_errors[0] if endpoint_ready else float("nan")

        source_matches = 0
        finite_comparisons = 0
        regrets: list[float] = []
        normalized_regrets: list[float] = []
        chosen_candidate_weights: list[float] = []
        preference_score_scale = 50.0 * (1.0 - float(quality_floor))
        for source_index, target_weight in enumerate(weights):
            scores = [
                _cross_weight_score(
                    candidate,
                    target_weight,
                    quality_floor,
                    reward_mode,
                    constraint_combination=constraint_combination,
                    cl_violation_penalty=cl_violation_penalty,
                    area_violation_penalty=area_violation_penalty,
                )
                for candidate in ordered
            ]
            if not scores or not math.isfinite(max(scores)):
                continue
            best_index = max(range(len(scores)), key=scores.__getitem__)
            source_score = scores[source_index]
            if not math.isfinite(source_score):
                continue
            finite_comparisons += 1
            source_matches += int(best_index == source_index)
            regret = float(scores[best_index] - source_score)
            regrets.append(regret)
            if preference_score_scale > 0.0:
                normalized_regrets.append(regret / preference_score_scale)
            chosen_candidate_weights.append(float(weights[best_index]))

        ld_monotonic = bool(finite_response and _nondecreasing(ld_values))
        area_monotonic = bool(finite_response and _nondecreasing(area_errors))
        details.append(
            {
                "checkpoint_timestep": timestep,
                "cl_scale": cl_scale,
                "area_target_ratio": area_target_ratio,
                "weight_count": len(weights),
                "ld_weights_ascending": weights,
                "ld_values": ld_values,
                "abs_area_target_errors": area_errors,
                "ld_delta_high_minus_low_ld_weight": ld_delta,
                "area_error_delta_ld_focused_minus_area_focused": area_error_delta,
                "ld_direction_correct": bool(math.isfinite(ld_delta) and ld_delta > 0.0),
                "area_direction_correct": bool(
                    math.isfinite(area_error_delta) and area_error_delta > 0.0
                ),
                "both_directions_correct": bool(
                    math.isfinite(ld_delta)
                    and math.isfinite(area_error_delta)
                    and ld_delta > 0.0
                    and area_error_delta > 0.0
                ),
                "ld_nondecreasing_across_all_weights": ld_monotonic,
                "area_error_nondecreasing_across_all_weights": area_monotonic,
                "both_nondecreasing_across_all_weights": bool(ld_monotonic and area_monotonic),
                "ld_weight_ld_correlation": _correlation(weights, ld_values) if finite_response else float("nan"),
                "ld_weight_area_error_correlation": (
                    _correlation(weights, area_errors) if finite_response else float("nan")
                ),
                "cross_weight_comparisons": finite_comparisons,
                "cross_weight_source_matches": source_matches,
                "cross_weight_source_match_rate": (
                    source_matches / finite_comparisons if finite_comparisons else 0.0
                ),
                "cross_weight_median_regret": median(regrets) if regrets else None,
                "cross_weight_max_regret": max(regrets) if regrets else None,
                "cross_weight_median_normalized_regret": (
                    median(normalized_regrets) if normalized_regrets else None
                ),
                "cross_weight_max_normalized_regret": (
                    max(normalized_regrets) if normalized_regrets else None
                ),
                "cross_weight_distinct_optimal_candidate_count": len(set(chosen_candidate_weights)),
                "cross_weight_chosen_candidate_weights": chosen_candidate_weights,
            }
        )

    by_checkpoint: dict[str, Any] = {}
    for timestep in sorted({int(row["checkpoint_timestep"]) for row in details}):
        selected = [row for row in details if int(row["checkpoint_timestep"]) == timestep]
        correlations_ld = [
            float(row["ld_weight_ld_correlation"])
            for row in selected
            if math.isfinite(float(row["ld_weight_ld_correlation"]))
        ]
        correlations_area = [
            float(row["ld_weight_area_error_correlation"])
            for row in selected
            if math.isfinite(float(row["ld_weight_area_error_correlation"]))
        ]
        regrets = [
            float(value)
            for row in selected
            for value in (
                []
                if row["cross_weight_median_regret"] is None
                else [row["cross_weight_median_regret"]]
            )
        ]
        normalized_regrets = [
            float(value)
            for row in selected
            for value in (
                []
                if row["cross_weight_median_normalized_regret"] is None
                else [row["cross_weight_median_normalized_regret"]]
            )
        ]
        total_comparisons = sum(int(row["cross_weight_comparisons"]) for row in selected)
        total_matches = sum(int(row["cross_weight_source_matches"]) for row in selected)
        by_checkpoint[str(timestep)] = {
            "group_count": len(selected),
            "weight_count_per_group": sorted({int(row["weight_count"]) for row in selected}),
            "ld_direction_success_rate": common.rate(selected, "ld_direction_correct"),
            "area_direction_success_rate": common.rate(selected, "area_direction_correct"),
            "both_directions_success_rate": common.rate(selected, "both_directions_correct"),
            "ld_all_weights_nondecreasing_rate": common.rate(
                selected, "ld_nondecreasing_across_all_weights"
            ),
            "area_error_all_weights_nondecreasing_rate": common.rate(
                selected, "area_error_nondecreasing_across_all_weights"
            ),
            "both_all_weights_nondecreasing_rate": common.rate(
                selected, "both_nondecreasing_across_all_weights"
            ),
            "mean_ld_weight_ld_correlation": (
                sum(correlations_ld) / len(correlations_ld) if correlations_ld else None
            ),
            "mean_ld_weight_area_error_correlation": (
                sum(correlations_area) / len(correlations_area) if correlations_area else None
            ),
            "cross_weight_source_match_rate": (
                total_matches / total_comparisons if total_comparisons else 0.0
            ),
            "median_of_group_median_regrets": median(regrets) if regrets else None,
            "median_of_group_median_normalized_regrets": (
                median(normalized_regrets) if normalized_regrets else None
            ),
            "maximum_group_regret": max(
                (
                    float(row["cross_weight_max_regret"])
                    for row in selected
                    if row["cross_weight_max_regret"] is not None
                ),
                default=None,
            ),
            "maximum_group_normalized_regret": max(
                (
                    float(row["cross_weight_max_normalized_regret"])
                    for row in selected
                    if row["cross_weight_max_normalized_regret"] is not None
                ),
                default=None,
            ),
            "groups_with_multiple_optimal_candidates": sum(
                int(row["cross_weight_distinct_optimal_candidate_count"] > 1)
                for row in selected
            ),
            "details": selected,
        }
    return by_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", default="models/reviewer_revision_v3_pilot")
    parser.add_argument(
        "--output-dir",
        default="results/reviewer_revision_v3_pilot/diagnostic_grid_5weights",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--baseline-cl", type=float, default=0.7531)
    parser.add_argument("--checkpoint-steps", type=int, nargs="+", default=list(DEFAULT_CHECKPOINT_STEPS))
    parser.add_argument(
        "--ld-weights",
        type=float,
        nargs="+",
        default=list(DEFAULT_LD_WEIGHTS),
        help="Predeclared L/D weights; area weight is always 1-w_ld.",
    )
    parser.add_argument(
        "--design-score-quality-floor",
        type=float,
        default=0.50,
        help="Must match the value used to train the checkpoint.",
    )
    parser.add_argument(
        "--reward-mode",
        choices=["weighted-sum", "tchebycheff"],
        default="weighted-sum",
        help="Must match the scalarization used to train the checkpoint.",
    )
    parser.add_argument(
        "--cl-gate-power",
        type=float,
        default=2.0,
        help="Must match training: 2.0 for legacy v3-v5, 1.0 for v6A.",
    )
    parser.add_argument(
        "--constraint-combination",
        choices=["multiplicative", "additive"],
        default="multiplicative",
        help="Must match the constraint combination used during training.",
    )
    parser.add_argument("--cl-violation-penalty", type=float, default=25.0)
    parser.add_argument("--area-violation-penalty", type=float, default=25.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    models_root = common.project_path(args.models_root)
    output_dir = common.project_path(args.output_dir)
    raw_path = output_dir / "v3_five_weight_grid_raw.csv"
    summary_path = output_dir / "v3_five_weight_grid_summary.json"
    if (raw_path.exists() or summary_path.exists()) and not args.force:
        raise SystemExit("Diagnostic outputs already exist. Use --force only for this pilot diagnostic.")
    output_dir.mkdir(parents=True, exist_ok=True)

    ld_weights = sorted({float(value) for value in args.ld_weights}, reverse=True)
    if len(ld_weights) < 2 or any(value < 0.0 or value > 1.0 for value in ld_weights):
        raise ValueError("--ld-weights requires at least two unique values in [0, 1].")
    quality_floor = float(args.design_score_quality_floor)
    if not 0.0 <= quality_floor <= 1.0:
        raise ValueError("--design-score-quality-floor must be in [0, 1].")
    if not math.isfinite(args.cl_gate_power) or args.cl_gate_power <= 0.0:
        raise ValueError("--cl-gate-power must be finite and positive.")
    if not math.isfinite(args.cl_violation_penalty) or args.cl_violation_penalty < 0.0:
        raise ValueError("--cl-violation-penalty must be finite and non-negative.")
    if not math.isfinite(args.area_violation_penalty) or args.area_violation_penalty < 0.0:
        raise ValueError("--area-violation-penalty must be finite and non-negative.")
    reward_mode = canonical_reward_mode(args.reward_mode)
    cl_gate_power = float(args.cl_gate_power)
    constraint_combination = str(args.constraint_combination)
    cl_violation_penalty = float(args.cl_violation_penalty)
    area_violation_penalty = float(args.area_violation_penalty)
    conditions = diagnostic_conditions(float(args.baseline_cl), ld_weights=ld_weights)
    rows: list[dict[str, Any]] = []
    checkpoints: dict[str, str] = {}
    for timestep in sorted(set(int(step) for step in args.checkpoint_steps)):
        checkpoint = common.resolve_checkpoint(models_root, int(args.seed), timestep)
        checkpoints[str(timestep)] = str(checkpoint)
        print(f"\nCheckpoint {timestep}: {checkpoint}")
        model = load_ppo_checkpoint(checkpoint, device=args.device)
        env = make_env(
            condition_pool=[conditions[0][1]],
            sample_condition_on_reset=False,
            training=False,
            reward_mode=reward_mode,
            design_score_quality_floor=quality_floor,
            cl_gate_power=cl_gate_power,
            constraint_combination=constraint_combination,
            cl_violation_penalty=cl_violation_penalty,
            area_violation_penalty=area_violation_penalty,
        )
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError(
                f"Checkpoint/environment observation mismatch: "
                f"{model.observation_space.shape} != {env.observation_space.shape}. "
                "Use this script only with compatible v3--v7 checkpoints."
            )
        initialization_calls = int(env.aero_solver_call_count)
        for index, (condition_id, condition) in enumerate(conditions, start=1):
            calls_before = int(env.aero_solver_call_count)
            try:
                result = evaluate_policy_once(
                    model,
                    env,
                    deterministic=True,
                    reset_options={"condition": asdict(condition), "random_start": False},
                )
                row = common.result_row(
                    result=result,
                    condition_id=condition_id,
                    condition=condition,
                    seed=int(args.seed),
                    timestep=timestep,
                    checkpoint=checkpoint,
                    solver_calls=int(env.aero_solver_call_count) - calls_before,
                    initialization_calls=initialization_calls if index == 1 else 0,
                )
                design = common.select_predeclared_design(result)
                row["cl_scale"] = float(condition.target_cl / float(args.baseline_cl))
                row["area_target_ratio"] = 0.5 * (
                    float(condition.area_min_ratio) + float(condition.area_max_ratio)
                )
                row["area_target"] = common.finite_float(design.get("area_target"))
                row["area_target_error_normalized"] = common.finite_float(
                    design.get("area_target_error_normalized")
                )
                row["abs_area_target_error_normalized"] = abs(
                    row["area_target_error_normalized"]
                )
                row["gate_area"] = common.finite_float(design.get("gate_area"))
                row["gate_total"] = common.finite_float(design.get("gate_total"))
                row["ld_quality"] = common.finite_float(design.get("ld_quality"))
                row["weighted_quality"] = common.finite_float(design.get("weighted_quality"))
                row["scalarized_quality"] = common.finite_float(design.get("scalarized_quality"))
                row["selection_rule"] = (
                    f"maximum_condition_{reward_mode}_{constraint_combination}_design_score_"
                    "in_one_deterministic_rollout"
                )
            except Exception as exc:
                row = common.error_row(
                    condition_id=condition_id,
                    condition=condition,
                    seed=int(args.seed),
                    timestep=timestep,
                    checkpoint=checkpoint,
                    solver_calls=int(env.aero_solver_call_count) - calls_before,
                    initialization_calls=initialization_calls if index == 1 else 0,
                    exc=exc,
                )
                row["cl_scale"] = float(condition.target_cl / float(args.baseline_cl))
                row["area_target_ratio"] = 0.5 * (
                    float(condition.area_min_ratio) + float(condition.area_max_ratio)
                )
                row["abs_area_target_error_normalized"] = float("nan")
                row["ld_quality"] = float("nan")
                row["weighted_quality"] = float("nan")
                row["scalarized_quality"] = float("nan")
            rows.append(row)
            print(
                f"  {index:02d}/{len(conditions)} {condition_id} "
                f"feasible={row['engineering_feasible']} high_q={row['high_quality_qarea49']}"
            )

    checkpoint_summaries: dict[str, Any] = {}
    for timestep in sorted(set(int(step) for step in args.checkpoint_steps)):
        timestep_rows = [row for row in rows if int(row["checkpoint_timestep"]) == timestep]
        checkpoint_summaries[str(timestep)] = {
            "overall": common.summarize_group(timestep_rows),
            "by_cl_scale": common.grouped_summary(timestep_rows, "cl_scale"),
            "by_ld_weight": common.grouped_summary(timestep_rows, "ld_weight"),
            "by_target_area_ratio": common.grouped_summary(timestep_rows, "area_target_ratio"),
        }

    summary = {
        "schema_version": "v3-target-area-five-weight-diagnostic-v1",
        "purpose": "pilot diagnosis only; not a final blind test",
        "selection_rule": (
            f"maximum condition-{reward_mode}-{constraint_combination} design score "
            "in one deterministic rollout"
        ),
        "engineering_feasible_definition": (
            "finite aero AND abs(relative CL error)<=0.02 AND area within requested interval"
        ),
        "high_quality_definition": "engineering feasible AND q_area>=49",
        "baseline_cl": float(args.baseline_cl),
        "seed": int(args.seed),
        "design_score_quality_floor": quality_floor,
        "reward_mode": reward_mode,
        "cl_gate_power": cl_gate_power,
        "constraint_combination": constraint_combination,
        "cl_violation_penalty": cl_violation_penalty,
        "area_violation_penalty": area_violation_penalty,
        "condition_count": len(conditions),
        "condition_grid": {
            "cl_scales": list(CL_SCALES),
            "ld_weights": ld_weights,
            "weight_pairs": [[value, 1.0 - value] for value in ld_weights],
            "area_ranges": [list(pair) for pair in AREA_RANGES],
        },
        "checkpoints": checkpoints,
        "checkpoint_summaries": checkpoint_summaries,
        "preference_response": preference_response(
            rows,
            quality_floor=quality_floor,
            reward_mode=reward_mode,
            constraint_combination=constraint_combination,
            cl_violation_penalty=cl_violation_penalty,
            area_violation_penalty=area_violation_penalty,
        ),
    }
    common.write_csv(raw_path, rows)
    temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(summary_path)
    print(f"\nRaw results: {raw_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
