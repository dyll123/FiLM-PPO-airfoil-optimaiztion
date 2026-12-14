"""Build the final 500/1000-call manuscript comparison without new XFOIL calls.

The 500-call FiLM-PPO rows are reconstructed from the chronological prefix
of the already frozen v9 final-test candidate records.  Candidate preparation
and selection use the same shared-pool implementation as the 1000-call final
evaluation.  The script validates that its 1000-call reconstruction reproduces
the previously frozen selected outputs before writing manuscript tables.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any, Iterable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.shared_candidate_pool import select_for_weights


RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "reviewer_revision_v9_markov_fix"
    / "final_blind_v9"
)
BUDGETS = (500, 1000)
SEEDS = (0, 1, 2)
METHOD_ORDER = ("MOEA/D", "NSGA-II", "FiLM-PPO")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finite_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite value: {value!r}")
    return number


def true_value(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def sample_std(values: Sequence[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def source_pool_id(condition: Mapping[str, Any]) -> str:
    source_id = str(condition["source_condition_id"])
    if "_w" not in source_id:
        raise ValueError(f"Cannot derive pool from condition: {source_id}")
    return source_id.rsplit("_w", 1)[0]


def selected_output_row(
    condition: Mapping[str, Any], selection: Mapping[str, Any]
) -> dict[str, Any]:
    """Apply the frozen v8/v9 selected-output schema without ML imports."""
    row = dict(selection)
    row.update(
        {
            "condition_id": str(condition["condition_id"]),
            "group_id": str(condition["group_id"]),
            "row_kind": str(condition["row_kind"]),
            "split": str(condition["split"]),
            "regime": str(condition["regime"]),
            "extrapolated_variables": condition.get(
                "extrapolated_variables", ""
            ),
            "weight_rank": condition.get("weight_rank", ""),
            "cl_scale": finite_float(condition["cl_scale"]),
            "target_cl": finite_float(condition["target_cl"]),
            "ld_weight": finite_float(condition["ld_weight"]),
            "area_weight": finite_float(condition["area_weight"]),
            "area_target_ratio": finite_float(
                condition["area_target_ratio"]
            ),
            "area_min_ratio": finite_float(condition["area_min_ratio"]),
            "area_max_ratio": finite_float(condition["area_max_ratio"]),
            "source_training_seed": int(
                finite_float(selection["training_seed"])
            ),
            "source_proposal_ld_weight": finite_float(
                selection["source_ld_weight"]
            ),
            "source_candidate_id": str(selection["candidate_id"]),
            "selection_rule": "frozen_shared_pool_normalized_weighted_sum",
        }
    )
    q_area = finite_float(row["q_area"])
    row["high_quality_qarea49"] = bool(
        true_value(row.get("engineering_feasible", False))
        and q_area >= 49.0
    )
    row["design_score"] = finite_float(
        row["shared_pool_selection_score"]
    )
    return row


def prefix_by_calls(
    rows: Sequence[Mapping[str, Any]], budget: int
) -> tuple[list[dict[str, Any]], int]:
    ordered = sorted(
        (dict(row) for row in rows),
        key=lambda row: (
            int(float(row["schedule_index"])),
            str(row["candidate_id"]),
        ),
    )
    prefix: list[dict[str, Any]] = []
    cumulative = 0
    for row in ordered:
        calls = int(float(row.get("aero_solver_calls") or 0))
        if calls < 0:
            raise ValueError("Candidate aerodynamic-call count cannot be negative")
        if cumulative + calls > budget:
            break
        prefix.append(row)
        cumulative += calls
    generated_calls = sum(
        int(float(row.get("aero_solver_calls") or 0)) for row in ordered
    )
    if generated_calls < budget - 1:
        raise RuntimeError(
            f"Candidate history reaches only {generated_calls} calls for "
            f"the nominal {budget}-call budget"
        )
    return prefix, cumulative


def reconstruct_film_outputs() -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
]:
    subset = read_csv(RESULTS_DIR / "baseline_group_subset.csv")
    pools: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in subset:
        pools[source_pool_id(row)].append(row)
    if len(pools) != 3 or any(len(rows) != 5 for rows in pools.values()):
        raise RuntimeError("Expected three baseline pools with five weights each")
    for rows in pools.values():
        rows.sort(key=lambda row: int(float(row["weight_rank"])))

    selected_rows: list[dict[str, Any]] = []
    pool_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        candidates = read_csv(
            RESULTS_DIR
            / "policy_evaluation"
            / f"seed_{seed}"
            / "candidate_rollouts.csv"
        )
        existing = {
            row["condition_id"]: row
            for row in read_csv(
                RESULTS_DIR
                / "policy_evaluation"
                / f"seed_{seed}"
                / "selected_outputs.csv"
            )
        }
        for budget in BUDGETS:
            for pool_id, conditions in sorted(pools.items()):
                pool_candidates = [
                    row for row in candidates if row["pool_id"] == pool_id
                ]
                prefix, calls_used = prefix_by_calls(pool_candidates, budget)
                weights = [finite_float(row["ld_weight"]) for row in conditions]
                result = select_for_weights(prefix, weights)
                outputs = [
                    selected_output_row(condition, selection)
                    for condition, selection in zip(
                        conditions, result["selections"], strict=True
                    )
                ]
                for output in outputs:
                    output.update(
                        {
                            "method": "FiLM-PPO",
                            "online_budget_per_pool": budget,
                            "candidate_solver_calls_used_for_pool": calls_used,
                            "candidate_count_used_for_pool": len(prefix),
                        }
                    )
                    selected_rows.append(output)
                prepared = result["prepared_pool"]
                pool_rows.append(
                    {
                        "method": "FiLM-PPO",
                        "seed": seed,
                        "online_budget_per_pool": budget,
                        "pool_id": pool_id,
                        "candidate_solver_calls_used": calls_used,
                        "candidate_count_used": len(prefix),
                        "raw_candidate_count": prepared["raw_candidate_count"],
                        "unique_candidate_count": prepared["unique_candidate_count"],
                        "engineering_feasible_candidate_count": prepared[
                            "engineering_feasible_candidate_count"
                        ],
                        "pareto_candidate_count": len(
                            prepared["pareto_candidates"]
                        ),
                    }
                )

                if budget == 1000:
                    for condition, output in zip(
                        conditions, outputs, strict=True
                    ):
                        frozen = existing[condition["source_condition_id"]]
                        reconstructed = str(output["source_candidate_id"])
                        expected = str(frozen["source_candidate_id"])
                        matches = reconstructed == expected
                        validation_rows.append(
                            {
                                "seed": seed,
                                "condition_id": condition["condition_id"],
                                "source_condition_id": condition[
                                    "source_condition_id"
                                ],
                                "reconstructed_candidate_id": reconstructed,
                                "frozen_candidate_id": expected,
                                "candidate_match": matches,
                                "ld_abs_difference": abs(
                                    finite_float(output["ld"])
                                    - finite_float(frozen["ld"])
                                ),
                                "utility_abs_difference": abs(
                                    finite_float(
                                        output["shared_pool_selection_score"]
                                    )
                                    - finite_float(
                                        frozen["shared_pool_selection_score"]
                                    )
                                ),
                            }
                        )

    if len(selected_rows) != len(BUDGETS) * len(SEEDS) * 15:
        raise RuntimeError(
            f"Expected {len(BUDGETS) * len(SEEDS) * 15} FiLM outputs, "
            f"found {len(selected_rows)}"
        )
    if not all(row["candidate_match"] for row in validation_rows):
        raise RuntimeError("The 1000-call reconstruction changed a frozen selection")
    if max(row["ld_abs_difference"] for row in validation_rows) > 1e-12:
        raise RuntimeError("The 1000-call reconstruction changed an L/D value")
    if max(row["utility_abs_difference"] for row in validation_rows) > 1e-12:
        raise RuntimeError("The 1000-call reconstruction changed a utility value")
    return selected_rows, pool_rows, validation_rows


def seed_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    if len(rows) != 15:
        raise RuntimeError(f"Expected 15 outputs per seed, found {len(rows)}")
    return {
        "mean_ld": mean(finite_float(row["ld"]) for row in rows),
        "mean_shared_pool_utility": mean(
            finite_float(row["shared_pool_selection_score"]) for row in rows
        ),
        "mean_area_quality": mean(
            finite_float(row["area_quality"]) for row in rows
        ),
        "median_abs_cl_error_pct": median(
            finite_float(row["abs_cl_error_pct"]) for row in rows
        ),
        "engineering_feasible_rate": mean(
            true_value(row["engineering_feasible"]) for row in rows
        ),
        "high_quality_qarea49_rate": mean(
            true_value(row["high_quality_qarea49"]) for row in rows
        ),
    }


def aggregate_seed_metrics(
    method: str,
    budget: int,
    rows: Sequence[Mapping[str, Any]],
    actual_calls: int,
    initialization_calls: int,
    pretraining_calls: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_seed: list[dict[str, Any]] = []
    seed_field = "source_training_seed" if method == "FiLM-PPO" else "algorithm_seed"
    for seed in SEEDS:
        values = [
            row for row in rows if int(float(row[seed_field])) == seed
        ]
        metrics = seed_metrics(values)
        per_seed.append(
            {
                "method": method,
                "online_budget_per_pool": budget,
                "seed": seed,
                **metrics,
            }
        )
    output: dict[str, Any] = {
        "method": method,
        "online_budget_per_pool": budget,
        "n_seeds": len(SEEDS),
        "selected_outputs_per_seed": 15,
        "actual_candidate_calls_all_seeds_three_pools": actual_calls,
        "environment_initialization_calls": initialization_calls,
        "estimated_pretraining_calls_all_seeds": pretraining_calls,
    }
    metric_names = (
        "mean_ld",
        "mean_shared_pool_utility",
        "mean_area_quality",
        "median_abs_cl_error_pct",
        "engineering_feasible_rate",
        "high_quality_qarea49_rate",
    )
    for metric in metric_names:
        values = [finite_float(row[metric]) for row in per_seed]
        output[f"{metric}_mean"] = mean(values)
        output[f"{metric}_sample_std"] = sample_std(values)
    return output, per_seed


def traditional_rows_by_method() -> dict[str, list[dict[str, str]]]:
    rows = read_csv(
        RESULTS_DIR
        / "traditional_baselines_shared_pool"
        / "baseline_selected_outputs.csv"
    )
    output: dict[str, list[dict[str, str]]] = {}
    for method in ("MOEA/D", "NSGA-II"):
        values = [row for row in rows if row["method"] == method]
        if len(values) != 45:
            raise RuntimeError(f"{method}: expected 45 outputs, found {len(values)}")
        output[method] = values
    return output


def format_pm(mean_value: float, std_value: float, digits: int) -> str:
    return f"${mean_value:.{digits}f}\\pm{std_value:.{digits}f}$"


def build_latex_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        (
            r"Method & \shortstack{Online calls\\per pool} & $L/D$ & "
            r"Utility & $q_A$ & \shortstack{Median $C_l$\\error (\%)} & "
            r"\shortstack{Engineering\\feasible (\%)} & "
            r"\shortstack{$q_{\mathrm{area}}\geq49$\\(\%)} \\"
        ),
        r"\midrule",
    ]
    for index, row in enumerate(rows):
        if index == 2:
            lines.append(r"\midrule")
        lines.append(
            " & ".join(
                (
                    str(row["method"]),
                    str(row["online_budget_per_pool"]),
                    format_pm(
                        finite_float(row["mean_ld_mean"]),
                        finite_float(row["mean_ld_sample_std"]),
                        3,
                    ),
                    format_pm(
                        finite_float(row["mean_shared_pool_utility_mean"]),
                        finite_float(
                            row["mean_shared_pool_utility_sample_std"]
                        ),
                        4,
                    ),
                    format_pm(
                        finite_float(row["mean_area_quality_mean"]),
                        finite_float(row["mean_area_quality_sample_std"]),
                        4,
                    ),
                    format_pm(
                        finite_float(row["median_abs_cl_error_pct_mean"]),
                        finite_float(
                            row["median_abs_cl_error_pct_sample_std"]
                        ),
                        3,
                    ),
                    format_pm(
                        100.0
                        * finite_float(row["engineering_feasible_rate_mean"]),
                        100.0
                        * finite_float(
                            row["engineering_feasible_rate_sample_std"]
                        ),
                        1,
                    ),
                    format_pm(
                        100.0
                        * finite_float(row["high_quality_qarea49_rate_mean"]),
                        100.0
                        * finite_float(
                            row["high_quality_qarea49_rate_sample_std"]
                        ),
                        1,
                    ),
                )
            )
            + r" \\"
        )
    lines.extend((r"\bottomrule", r"\end{tabular}", ""))
    return "\n".join(lines)


def main() -> None:
    film_outputs, pool_rows, validation_rows = reconstruct_film_outputs()
    comparison_rows: list[dict[str, Any]] = []
    per_seed_rows: list[dict[str, Any]] = []

    traditional = traditional_rows_by_method()
    runs = read_csv(RESULTS_DIR / "traditional_baselines_shared_pool" / "baseline_run_summary.csv")
    for method in ("MOEA/D", "NSGA-II"):
        records = [r for r in runs if r["method"] == method]
        if len(records) != len(SEEDS) * 3:
            raise ValueError(f"Expected one {method} run per seed and base requirement")
        aggregate, per_seed = aggregate_seed_metrics(
            method=method,
            budget=1000,
            rows=traditional[method],
            actual_calls=sum(int(r["optimizer_aero_solver_calls"]) for r in records),
            initialization_calls=sum(int(r["environment_initialization_aero_calls"]) for r in records),
            pretraining_calls=0,
        )
        comparison_rows.append(aggregate)
        per_seed_rows.extend(per_seed)

    actual_film_calls = {
        budget: sum(
            int(row["candidate_solver_calls_used"])
            for row in pool_rows
            if int(row["online_budget_per_pool"]) == budget
        )
        for budget in BUDGETS
    }
    protocol = json.loads((RESULTS_DIR / "protocol.json").read_bytes())
    training_calls = int(protocol["pretraining_budget"]["estimated_total_training_aero_solver_calls"])
    init_calls = sum(
        int(json.loads((RESULTS_DIR / "policy_evaluation" / f"seed_{seed}" / "blind_summary.json")
                       .read_bytes())["online_aero_budget"]["environment_initialization_aero_calls"])
        for seed in SEEDS
    )
    for budget in BUDGETS:
        budget_rows = [
            row
            for row in film_outputs
            if int(row["online_budget_per_pool"]) == budget
        ]
        aggregate, per_seed = aggregate_seed_metrics(
            method="FiLM-PPO",
            budget=budget,
            rows=budget_rows,
            actual_calls=actual_film_calls[budget],
            initialization_calls=init_calls,
            pretraining_calls=training_calls,
        )
        comparison_rows.append(aggregate)
        per_seed_rows.extend(per_seed)

    output_dir = RESULTS_DIR / "policy_evaluation" / "final_budget_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "film_selected_outputs.csv", film_outputs)
    write_csv(output_dir / "film_pool_summary.csv", pool_rows)
    write_csv(output_dir / "reconstruction_validation.csv", validation_rows)
    write_csv(output_dir / "per_seed_summary.csv", per_seed_rows)
    write_csv(output_dir / "comparison_summary.csv", comparison_rows)

    manuscript_source = output_dir / "table06_budget_comparison_source.csv"
    manuscript_tex = output_dir / "table06_budget_comparison.tex"
    write_csv(manuscript_source, comparison_rows)
    manuscript_tex.write_text(
        build_latex_rows(comparison_rows), encoding="utf-8"
    )
    report = {
        "schema_version": "v9-final-prefix-budget-comparison-v1",
        "source": "chronological prefixes of frozen v9 candidate records",
        "new_aerodynamic_calls": 0,
        "budgets": list(BUDGETS),
        "method_order": [
            {"method": row["method"], "budget": row["online_budget_per_pool"]}
            for row in comparison_rows
        ],
        "film_actual_candidate_calls_all_seeds_three_pools": actual_film_calls,
        "reconstruction_validation": {
            "conditions_checked": len(validation_rows),
            "candidate_matches": sum(
                bool(row["candidate_match"]) for row in validation_rows
            ),
            "maximum_ld_abs_difference": max(
                row["ld_abs_difference"] for row in validation_rows
            ),
            "maximum_utility_abs_difference": max(
                row["utility_abs_difference"] for row in validation_rows
            ),
        },
    }
    with (output_dir / "budget_comparison_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"Wrote final budget comparison to {output_dir}")
    print(f"Wrote manuscript table to {manuscript_tex}")


if __name__ == "__main__":
    main()
