"""Selection helpers for reporting and best-of-N policy inference.

The training reward remains the environment design score.  For few-shot
reporting, however, we want a stricter engineering selection rule: first pass
the Cl gate, then keep enough area satisfaction, then prefer the highest L/D.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence


DEFAULT_Q_AREA_SELECTION_FLOOR = 49.0
DESIGN_FIELDS: Sequence[str] = (
    "best_selection_design",
    "reported_best_design",
    "best_feasible_design",
    "best_reward_design",
    "final_objectives",
    "final_design",
)


def safe_float(value: object, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def constrained_ld_selection_components(
    design: Mapping | None,
    *,
    q_area_floor: float = DEFAULT_Q_AREA_SELECTION_FLOOR,
) -> dict:
    """Return a scalar rank that prefers feasible, area-ready, high-L/D designs."""
    if not isinstance(design, Mapping) or not design:
        return {
            "selection_score": -float("inf"),
            "selection_stage": "missing_design",
            "selection_metric": "feasible_qarea_then_ld",
            "selection_q_area_floor": float(q_area_floor),
            "selection_area_ready": False,
        }

    ld = safe_float(design.get("ld_mean"), -float("inf"))
    q_area = safe_float(design.get("q_area"), -float("inf"))
    reward = safe_float(design.get("reward"), safe_float(design.get("reward_unclipped"), -float("inf")))
    cl_error_abs = abs(safe_float(design.get("cl_error_rel"), float("inf")))
    gate_cl = safe_float(design.get("gate_cl"), safe_float(design.get("gate_total"), 0.0))
    feasible_cl = bool(design.get("is_feasible_gate", False)) and math.isfinite(cl_error_abs)
    area_ready = math.isfinite(q_area) and q_area >= float(q_area_floor)
    ld_term = ld if math.isfinite(ld) else -100.0
    q_term = q_area if math.isfinite(q_area) else -100.0
    cl_penalty = cl_error_abs if math.isfinite(cl_error_abs) else 10.0

    if feasible_cl and area_ready:
        score = 1_000_000.0 + ld_term + 0.001 * min(q_term, float(q_area_floor)) - 0.05 * cl_penalty
        stage = "feasible_area_ready_ld"
    elif feasible_cl:
        reward_term = reward if math.isfinite(reward) else 0.0
        score = 500_000.0 + reward_term + 0.05 * ld_term + 0.10 * q_term - 5.0 * cl_penalty
        stage = "feasible_area_recovery"
    else:
        reward_term = reward if math.isfinite(reward) else -100.0
        score = reward_term - 1_000.0 + 100.0 * gate_cl + 0.01 * q_term + 0.001 * ld_term
        stage = "infeasible_recovery"

    return {
        "selection_score": float(score),
        "selection_stage": stage,
        "selection_metric": "feasible_qarea_then_ld",
        "selection_q_area_floor": float(q_area_floor),
        "selection_area_ready": bool(area_ready),
        "selection_feasible_cl": bool(feasible_cl),
        "selection_ld_mean": float(ld_term),
        "selection_q_area": float(q_term),
        "selection_cl_error_abs": float(cl_penalty),
    }


def iter_design_candidates_from_result(result: Mapping | None, *, include_rollouts: bool = True) -> Iterable[tuple[dict, str]]:
    if not isinstance(result, Mapping):
        return
    for field in DESIGN_FIELDS:
        design = result.get(field)
        if isinstance(design, dict) and design:
            yield design, field
    if include_rollouts:
        for idx, rollout in enumerate(result.get("evaluation_rollouts") or []):
            if not isinstance(rollout, Mapping):
                continue
            for design, source in iter_design_candidates_from_result(rollout, include_rollouts=False):
                yield design, f"evaluation_rollouts[{idx}].{source}"


def best_design_from_result(
    result: Mapping | None,
    *,
    q_area_floor: float = DEFAULT_Q_AREA_SELECTION_FLOOR,
) -> tuple[dict, str, dict]:
    candidates = []
    for design, source in iter_design_candidates_from_result(result):
        metrics = constrained_ld_selection_components(design, q_area_floor=q_area_floor)
        candidates.append((safe_float(metrics.get("selection_score"), -float("inf")), design, source, metrics))
    if not candidates:
        metrics = constrained_ld_selection_components(None, q_area_floor=q_area_floor)
        return {}, "", metrics
    _, design, source, metrics = max(
        candidates,
        key=lambda item: (
            item[0],
            safe_float(item[1].get("ld_mean"), -float("inf")),
            safe_float(item[1].get("q_area"), -float("inf")),
        ),
    )
    return dict(design), str(source), dict(metrics)


def result_selection_components(
    result: Mapping | None,
    *,
    q_area_floor: float = DEFAULT_Q_AREA_SELECTION_FLOOR,
) -> dict:
    design, source, metrics = best_design_from_result(result, q_area_floor=q_area_floor)
    out = dict(metrics)
    out["selection_design_source"] = source
    out["selection_design_ld_mean"] = safe_float(design.get("ld_mean"), -float("inf"))
    out["selection_design_q_area"] = safe_float(design.get("q_area"), -float("inf"))
    return out


def result_selection_score(
    result: Mapping | None,
    *,
    q_area_floor: float = DEFAULT_Q_AREA_SELECTION_FLOOR,
) -> float:
    return safe_float(
        result_selection_components(result, q_area_floor=q_area_floor).get("selection_score"),
        -float("inf"),
    )
