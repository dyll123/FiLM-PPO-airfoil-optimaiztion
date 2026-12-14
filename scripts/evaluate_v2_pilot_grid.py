"""Evaluate the v2 pilot on a fixed 27-condition in-grid diagnostic set.

This script is deliberately separate from the frozen continuous blind test.
It uses only training-grid boundary/centre conditions and reports engineering
feasibility (CL and area constraints) separately from the stricter q_area>=49
high-quality criterion.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.multi_objective_env import EpisodeCondition
from src.optimization.sb3_checkpoint import load_ppo_checkpoint
from train_rl import evaluate_policy_once, make_env


CL_SCALES = (0.96, 1.00, 1.04)
WEIGHT_PAIRS = ((0.80, 0.20), (0.60, 0.40), (0.40, 0.60))
AREA_RANGES = ((0.975, 1.035), (0.985, 1.025), (0.995, 1.015))
DEFAULT_CHECKPOINT_STEPS = (25000, 50000, 75000, 100000)


def project_path(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def finite_float(value: Any, default: float = float("nan")) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def diagnostic_conditions(baseline_cl: float) -> list[tuple[str, EpisodeCondition]]:
    """Return the predeclared 3x3x3 boundary/centre subset of the 135-grid."""

    conditions: list[tuple[str, EpisodeCondition]] = []
    for cl_scale in CL_SCALES:
        for ld_weight, area_weight in WEIGHT_PAIRS:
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


def resolve_checkpoint(models_root: Path, seed: int, timestep: int) -> Path:
    checkpoint = (
        models_root
        / f"seed_{seed}"
        / "checkpoints"
        / f"ppo_airfoil_conditional_film_{timestep}_steps.zip"
    )
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    return checkpoint.resolve()


def select_predeclared_design(result: Mapping[str, Any]) -> Mapping[str, Any]:
    """Use the maximum trained design-score candidate from one rollout."""

    return (
        result.get("best_reward_design")
        or result.get("reported_best_design")
        or result.get("final_design")
        or {}
    )


def result_row(
    *,
    result: Mapping[str, Any],
    condition_id: str,
    condition: EpisodeCondition,
    seed: int,
    timestep: int,
    checkpoint: Path,
    solver_calls: int,
    initialization_calls: int,
) -> dict[str, Any]:
    design = select_predeclared_design(result)
    cl_error_rel = finite_float(design.get("cl_error_rel"))
    area_value = finite_float(design.get("area"))
    area_min = finite_float(design.get("area_min"))
    area_max = finite_float(design.get("area_max"))
    q_area = finite_float(design.get("q_area"))
    ld_value = finite_float(design.get("ld_mean"))
    score = finite_float(design.get("reward"), finite_float(design.get("reward_unclipped")))
    aero_valid = bool(
        design.get("reward_components", {}).get(
            "aero_valid", math.isfinite(ld_value)
        )
    )
    cl_feasible = math.isfinite(cl_error_rel) and abs(cl_error_rel) <= 0.02
    area_feasible = (
        math.isfinite(area_value)
        and math.isfinite(area_min)
        and math.isfinite(area_max)
        and area_min <= area_value <= area_max
    )
    engineering_feasible = bool(aero_valid and cl_feasible and area_feasible)
    high_quality = bool(engineering_feasible and math.isfinite(q_area) and q_area >= 49.0)
    trajectory = list(result.get("trajectory") or [])
    invalid_steps = sum(
        1
        for item in trajectory
        if isinstance(item, Mapping) and not bool(item.get("aero_valid", False))
    )
    return {
        "condition_id": condition_id,
        "training_seed": int(seed),
        "checkpoint_timestep": int(timestep),
        "checkpoint_path": str(checkpoint),
        "cl_scale": float(condition.target_cl / 0.7531),
        "target_cl": float(condition.target_cl),
        "ld_weight": float(condition.ld_ratio),
        "area_weight": float(condition.area),
        "area_min_ratio": float(condition.area_min_ratio),
        "area_max_ratio": float(condition.area_max_ratio),
        "deterministic": bool(result.get("deterministic", True)),
        "random_start": False,
        "rollout_steps": int(len(trajectory)),
        "aero_solver_calls": int(solver_calls),
        "environment_initialization_aero_calls": int(initialization_calls),
        "invalid_aero_steps": int(invalid_steps),
        "aero_valid": bool(aero_valid),
        "cl_feasible": bool(cl_feasible),
        "area_feasible": bool(area_feasible),
        "engineering_feasible": bool(engineering_feasible),
        "high_quality_qarea49": bool(high_quality),
        "design_score": score,
        "episode_reward": finite_float(result.get("episode_reward")),
        "cl": finite_float(design.get("cl_cruise")),
        "cl_error_rel": cl_error_rel,
        "abs_cl_error_pct": 100.0 * abs(cl_error_rel) if math.isfinite(cl_error_rel) else float("nan"),
        "cd": finite_float(design.get("cd_cruise")),
        "ld": ld_value,
        "ld_ratio_to_baseline": finite_float(design.get("ld_ratio_to_baseline")),
        "area_value": area_value,
        "area_min": area_min,
        "area_max": area_max,
        "q_area": q_area,
        "area_quality": finite_float(design.get("area_quality")),
        "selection_rule": "maximum_trained_design_score_in_one_deterministic_rollout",
    }


def error_row(
    *,
    condition_id: str,
    condition: EpisodeCondition,
    seed: int,
    timestep: int,
    checkpoint: Path,
    solver_calls: int,
    initialization_calls: int,
    exc: Exception,
) -> dict[str, Any]:
    return {
        "condition_id": condition_id,
        "training_seed": int(seed),
        "checkpoint_timestep": int(timestep),
        "checkpoint_path": str(checkpoint),
        "cl_scale": float(condition.target_cl / 0.7531),
        "target_cl": float(condition.target_cl),
        "ld_weight": float(condition.ld_ratio),
        "area_weight": float(condition.area),
        "area_min_ratio": float(condition.area_min_ratio),
        "area_max_ratio": float(condition.area_max_ratio),
        "deterministic": True,
        "random_start": False,
        "rollout_steps": 0,
        "aero_solver_calls": int(solver_calls),
        "environment_initialization_aero_calls": int(initialization_calls),
        "invalid_aero_steps": 0,
        "aero_valid": False,
        "cl_feasible": False,
        "area_feasible": False,
        "engineering_feasible": False,
        "high_quality_qarea49": False,
        "selection_rule": "evaluation_exception_recorded_as_failure",
        "evaluation_error": f"{type(exc).__name__}: {exc}",
    }


def numeric(values: Iterable[Any]) -> list[float]:
    return [value for item in values if math.isfinite(value := finite_float(item))]


def rate(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    return sum(bool(row.get(key, False)) for row in rows) / len(rows) if rows else 0.0


def summarize_group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scores = numeric(row.get("design_score") for row in rows)
    feasible_scores = numeric(
        row.get("design_score") for row in rows if row.get("engineering_feasible", False)
    )
    cl_errors = numeric(row.get("abs_cl_error_pct") for row in rows)
    return {
        "n_rollouts": int(len(rows)),
        "aero_valid_rate": rate(rows, "aero_valid"),
        "cl_feasible_rate": rate(rows, "cl_feasible"),
        "area_feasible_rate": rate(rows, "area_feasible"),
        "engineering_feasible_rate": rate(rows, "engineering_feasible"),
        "high_quality_qarea49_rate": rate(rows, "high_quality_qarea49"),
        "median_design_score": median(scores) if scores else None,
        "median_feasible_design_score": median(feasible_scores) if feasible_scores else None,
        "median_abs_cl_error_pct": median(cl_errors) if cl_errors else None,
        "worst_abs_cl_error_pct": max(cl_errors) if cl_errors else None,
        "total_aero_solver_calls": sum(int(row.get("aero_solver_calls", 0)) for row in rows),
        "total_invalid_aero_steps": sum(int(row.get("invalid_aero_steps", 0)) for row in rows),
    }


def grouped_summary(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    values = sorted({row[key] for row in rows})
    return {
        str(value): summarize_group([row for row in rows if row[key] == value])
        for value in values
    }


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", default="models/reviewer_revision_v2_pilot")
    parser.add_argument("--output-dir", default="results/reviewer_revision_v2_pilot/diagnostic_grid")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--baseline-cl", type=float, default=0.7531)
    parser.add_argument("--checkpoint-steps", type=int, nargs="+", default=list(DEFAULT_CHECKPOINT_STEPS))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    models_root = project_path(args.models_root)
    output_dir = project_path(args.output_dir)
    raw_path = output_dir / "pilot_grid_raw.csv"
    summary_path = output_dir / "pilot_grid_summary.json"
    if (raw_path.exists() or summary_path.exists()) and not args.force:
        raise SystemExit("Diagnostic outputs already exist. Use --force to replace this pilot-only diagnostic.")
    output_dir.mkdir(parents=True, exist_ok=True)

    conditions = diagnostic_conditions(float(args.baseline_cl))
    rows: list[dict[str, Any]] = []
    checkpoints: dict[str, str] = {}
    for timestep in sorted(set(int(step) for step in args.checkpoint_steps)):
        checkpoint = resolve_checkpoint(models_root, int(args.seed), timestep)
        checkpoints[str(timestep)] = str(checkpoint)
        print(f"\nCheckpoint {timestep}: {checkpoint}")
        model = load_ppo_checkpoint(checkpoint, device=args.device)
        first_condition = conditions[0][1]
        env = make_env(
            condition_pool=[first_condition],
            sample_condition_on_reset=False,
            training=False,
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
                row = result_row(
                    result=result,
                    condition_id=condition_id,
                    condition=condition,
                    seed=int(args.seed),
                    timestep=timestep,
                    checkpoint=checkpoint,
                    solver_calls=int(env.aero_solver_call_count) - calls_before,
                    initialization_calls=initialization_calls if index == 1 else 0,
                )
            except Exception as exc:  # retain every predeclared condition in the denominator
                row = error_row(
                    condition_id=condition_id,
                    condition=condition,
                    seed=int(args.seed),
                    timestep=timestep,
                    checkpoint=checkpoint,
                    solver_calls=int(env.aero_solver_call_count) - calls_before,
                    initialization_calls=initialization_calls if index == 1 else 0,
                    exc=exc,
                )
            rows.append(row)
            print(
                f"  {index:02d}/{len(conditions)} {condition_id} "
                f"feasible={row['engineering_feasible']} high_q={row['high_quality_qarea49']}"
            )

    checkpoint_summaries: dict[str, Any] = {}
    for timestep in sorted(set(int(step) for step in args.checkpoint_steps)):
        timestep_rows = [row for row in rows if int(row["checkpoint_timestep"]) == timestep]
        checkpoint_summaries[str(timestep)] = {
            "overall": summarize_group(timestep_rows),
            "by_cl_scale": grouped_summary(timestep_rows, "cl_scale"),
            "by_ld_weight": grouped_summary(timestep_rows, "ld_weight"),
            "by_area_range": grouped_summary(timestep_rows, "area_min_ratio"),
        }

    summary = {
        "schema_version": "v2-pilot-in-grid-diagnostic-v1",
        "purpose": "pilot diagnosis only; not a final blind test",
        "selection_rule": "maximum trained design score in one deterministic rollout",
        "engineering_feasible_definition": "finite aero AND abs(relative CL error)<=0.02 AND area within [area_min, area_max]",
        "high_quality_definition": "engineering feasible AND q_area>=49",
        "baseline_cl": float(args.baseline_cl),
        "seed": int(args.seed),
        "condition_count": len(conditions),
        "condition_grid": {
            "cl_scales": list(CL_SCALES),
            "weight_pairs": [list(pair) for pair in WEIGHT_PAIRS],
            "area_ranges": [list(pair) for pair in AREA_RANGES],
        },
        "checkpoints": checkpoints,
        "checkpoint_summaries": checkpoint_summaries,
    }
    write_csv(raw_path, rows)
    temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(summary_path)
    print(f"\nRaw results: {raw_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
