"""Aggregate the three v9 policy seeds and frozen traditional baselines.

This script performs no aerodynamic evaluation and does not rerun selection.
It only verifies immutable artifacts, computes seed-level statistics, and
builds the paper-facing final report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any, Dict, Iterable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_v9_final_blind_protocol import SCHEMA_VERSION
from src.optimization.continuous_benchmark import json_safe, sha256_file, write_json_atomic


REPORT_SCHEMA_VERSION = "v9-final-combined-report-v1"
POLICY_REPORT_SCHEMA_VERSION = "v9-final-policy-seed-report-v1"
BASELINE_REPORT_SCHEMA_VERSION = (
    "v9-final-shared-pool-traditional-baseline-report-v1"
)


def project_path(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_csv(path: Path) -> list[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_rows_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if not fields:
        fields = ["row_id"]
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


def number(value: Any, default: float = float("nan")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def truth(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def finite_values(rows: Iterable[Mapping[str, Any]], key: str) -> list[float]:
    values = [number(row.get(key)) for row in rows]
    return [value for value in values if math.isfinite(value)]


def metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    count = len(rows)
    ld_values = finite_values(rows, "ld")
    utility_values = finite_values(rows, "shared_pool_selection_score")
    if not utility_values:
        utility_values = finite_values(rows, "design_score")
    area_values = finite_values(rows, "area_quality")
    cl_errors = finite_values(rows, "abs_cl_error_pct")
    feasible_count = sum(truth(row.get("engineering_feasible")) for row in rows)
    high_quality_count = sum(truth(row.get("high_quality_qarea49")) for row in rows)
    return {
        "n_selected_outputs": count,
        "aero_valid_rate": (
            sum(truth(row.get("aero_valid")) for row in rows) / count if count else 0.0
        ),
        "cl_feasible_rate": (
            sum(truth(row.get("cl_feasible")) for row in rows) / count if count else 0.0
        ),
        "area_feasible_rate": (
            sum(truth(row.get("area_feasible")) for row in rows) / count if count else 0.0
        ),
        "engineering_feasible_rate": feasible_count / count if count else 0.0,
        "high_quality_qarea49_rate": high_quality_count / count if count else 0.0,
        "mean_ld": mean(ld_values) if ld_values else None,
        "median_ld": median(ld_values) if ld_values else None,
        "mean_shared_pool_utility": mean(utility_values) if utility_values else None,
        "mean_area_quality": mean(area_values) if area_values else None,
        "median_abs_cl_error_pct": median(cl_errors) if cl_errors else None,
        "worst_abs_cl_error_pct": max(cl_errors) if cl_errors else None,
    }


def distribution(values: Sequence[Any]) -> Dict[str, Any]:
    finite = [number(value) for value in values]
    finite = [value for value in finite if math.isfinite(value)]
    sample_std = stdev(finite) if len(finite) >= 2 else None
    t_critical_95 = {
        2: 12.706,
        3: 4.303,
        4: 3.182,
        5: 2.776,
    }.get(len(finite))
    half_width = (
        t_critical_95 * sample_std / math.sqrt(len(finite))
        if t_critical_95 is not None and sample_std is not None
        else None
    )
    center = mean(finite) if finite else None
    return {
        "n_seeds": len(finite),
        "mean": center,
        "sample_std": sample_std,
        "ci95_t_lower": center - half_width if half_width is not None else None,
        "ci95_t_upper": center + half_width if half_width is not None else None,
        "minimum": min(finite) if finite else None,
        "maximum": max(finite) if finite else None,
    }


def seed_aggregate(
    rows: Sequence[Mapping[str, Any]], seed_field: str
) -> Dict[str, Any]:
    seeds = sorted({int(number(row.get(seed_field), -1)) for row in rows})
    by_seed = {
        str(seed): metrics(
            [row for row in rows if int(number(row.get(seed_field), -1)) == seed]
        )
        for seed in seeds
    }
    metric_keys = (
        "engineering_feasible_rate",
        "high_quality_qarea49_rate",
        "mean_ld",
        "mean_shared_pool_utility",
        "mean_area_quality",
        "median_abs_cl_error_pct",
        "worst_abs_cl_error_pct",
    )
    return {
        "pooled_descriptive": metrics(rows),
        "by_seed": by_seed,
        "across_seed": {
            key: distribution([row[key] for row in by_seed.values()])
            for key in metric_keys
        },
    }


def preference_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "group_seed_trials": 0,
            "both_monotonic_rate": None,
            "ld_strict_endpoint_response_rate": None,
            "area_strict_endpoint_response_rate": None,
            "mean_distinct_selected_candidates": None,
        }
    distinct = finite_values(rows, "distinct_selected_candidates")
    return {
        "group_seed_trials": len(rows),
        "both_monotonic_rate": mean(truth(row.get("both_monotonic")) for row in rows),
        "ld_strict_endpoint_response_rate": mean(
            truth(row.get("ld_strict_endpoint_response")) for row in rows
        ),
        "area_strict_endpoint_response_rate": mean(
            truth(row.get("area_strict_endpoint_response")) for row in rows
        ),
        "mean_distinct_selected_candidates": mean(distinct) if distinct else None,
    }


def validated_protocol(path: Path) -> Dict[str, Any]:
    protocol = read_json(path)
    if protocol.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported v9 final protocol: {protocol.get('schema_version')!r}")
    if protocol.get("status") != "frozen_before_final_blind_evaluation":
        raise ValueError("The final protocol is not frozen")
    for filename, expected in (protocol.get("file_sha256") or {}).items():
        candidate = path.parent / filename
        if sha256_file(candidate) != expected:
            raise RuntimeError(f"Frozen final input changed: {candidate}")
    return protocol


def verify_report_identity(
    report: Mapping[str, Any],
    *,
    expected_schema: str,
    protocol_hash: str,
    path: Path,
) -> None:
    if report.get("schema_version") != expected_schema:
        raise ValueError(f"Unexpected report schema at {path}")
    if report.get("protocol_sha256") != protocol_hash:
        raise RuntimeError(f"Report is tied to another protocol: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="results/reviewer_revision_v9_markov_fix/final_blind_v9/protocol.json",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    protocol_path = project_path(args.protocol)
    protocol = validated_protocol(protocol_path)
    protocol_hash = sha256_file(protocol_path)
    frozen_seeds = sorted(
        int(value) for value in protocol["training_runs"]["seeds"]
    )
    seeds = sorted(set(int(value) for value in args.seeds))
    if seeds != frozen_seeds:
        raise ValueError(f"Final report requires all frozen training seeds {frozen_seeds}")

    policy_root = protocol_path.parent / "policy_evaluation"
    policy_rows: list[Dict[str, Any]] = []
    preference_rows: list[Dict[str, Any]] = []
    policy_reports: Dict[str, Any] = {}
    policy_artifacts: Dict[str, Any] = {}
    for seed in seeds:
        seed_dir = policy_root / f"seed_{seed}"
        summary_path = seed_dir / "blind_summary.json"
        selected_path = seed_dir / "selected_outputs.csv"
        preference_path = seed_dir / "preference_groups.csv"
        summary = read_json(summary_path)
        verify_report_identity(
            summary,
            expected_schema=POLICY_REPORT_SCHEMA_VERSION,
            protocol_hash=protocol_hash,
            path=summary_path,
        )
        if int(summary.get("training_seed", -1)) != seed:
            raise RuntimeError(f"Policy report seed mismatch: {summary_path}")
        selected = read_csv(selected_path)
        preferences = read_csv(preference_path)
        if len(selected) != int(protocol["sampling"]["condition_count"]):
            raise RuntimeError(f"Seed {seed} selected-output count is incomplete")
        for row in selected:
            row["evaluation_training_seed"] = seed
        for row in preferences:
            row["evaluation_training_seed"] = seed
        policy_rows.extend(selected)
        preference_rows.extend(preferences)
        policy_reports[str(seed)] = summary
        policy_artifacts[str(seed)] = {
            path.name: {"path": portable_path(path), "sha256": sha256_file(path)}
            for path in (summary_path, selected_path, preference_path)
        }
    expected_preference_trials = (
        int(protocol["sampling"]["paired_preference_group_count"]) * len(seeds)
    )
    if len(preference_rows) != expected_preference_trials:
        raise RuntimeError(
            f"Expected {expected_preference_trials} policy preference group-seed "
            f"trials, found {len(preference_rows)}"
        )

    baseline_dir = protocol_path.parent / "traditional_baselines_shared_pool"
    baseline_report_path = baseline_dir / "baseline_report.json"
    baseline_outputs_path = baseline_dir / "baseline_selected_outputs.csv"
    baseline_preference_path = baseline_dir / "baseline_preference_groups.csv"
    baseline_report = read_json(baseline_report_path)
    verify_report_identity(
        baseline_report,
        expected_schema=BASELINE_REPORT_SCHEMA_VERSION,
        protocol_hash=protocol_hash,
        path=baseline_report_path,
    )
    if int(baseline_report.get("postprocess_aero_solver_calls", -1)) != 0:
        raise RuntimeError("Traditional baseline used forbidden postprocessing XFOIL calls")
    baseline_rows = read_csv(baseline_outputs_path)
    baseline_preferences = read_csv(baseline_preference_path)

    subset_path = protocol_path.parent / "baseline_group_subset.csv"
    subset = read_csv(subset_path)
    source_ids = {str(row["source_condition_id"]) for row in subset}
    baseline_ids = {str(row["condition_id"]) for row in subset}
    expected_baseline_output_count = (
        len(baseline_ids)
        * len(protocol["traditional_baselines"]["methods"])
        * len(protocol["traditional_baselines"]["algorithm_seeds"])
    )
    if len(baseline_rows) != expected_baseline_output_count:
        raise RuntimeError(
            f"Expected {expected_baseline_output_count} traditional-baseline "
            f"outputs, found {len(baseline_rows)}"
        )
    policy_subset = [
        row for row in policy_rows if str(row.get("condition_id")) in source_ids
    ]
    baseline_subset = [
        row for row in baseline_rows if str(row.get("condition_id")) in baseline_ids
    ]
    expected_policy_subset_count = len(source_ids) * len(seeds)
    if len(policy_subset) != expected_policy_subset_count:
        raise RuntimeError(
            f"Expected {expected_policy_subset_count} policy baseline-subset outputs, "
            f"found {len(policy_subset)}"
        )

    method_labels = sorted({str(row.get("method")) for row in baseline_subset})
    policy_subset_summary = seed_aggregate(
        policy_subset, "evaluation_training_seed"
    )
    method_summaries = {
        method: seed_aggregate(
            [row for row in baseline_subset if str(row.get("method")) == method],
            "algorithm_seed",
        )
        for method in method_labels
    }
    policy_subset_mean = policy_subset_summary["across_seed"]
    comparisons: Dict[str, Any] = {}
    comparison_rows: list[Dict[str, Any]] = []
    for method, summary in method_summaries.items():
        baseline_mean = summary["across_seed"]
        gaps: Dict[str, Any] = {}
        row: Dict[str, Any] = {"comparator": method}
        for metric_key in (
            "mean_ld",
            "mean_shared_pool_utility",
            "engineering_feasible_rate",
            "high_quality_qarea49_rate",
            "mean_area_quality",
        ):
            policy_value = policy_subset_mean[metric_key]["mean"]
            baseline_value = baseline_mean[metric_key]["mean"]
            gap = (
                policy_value - baseline_value
                if policy_value is not None and baseline_value is not None
                else None
            )
            gaps[metric_key] = {
                "policy_across_training_seed_mean": policy_value,
                "policy_across_training_seed_sample_std": policy_subset_mean[
                    metric_key
                ]["sample_std"],
                "baseline_across_algorithm_seed_mean": baseline_value,
                "baseline_across_algorithm_seed_sample_std": baseline_mean[
                    metric_key
                ]["sample_std"],
                "policy_minus_baseline": gap,
            }
            row[f"policy_{metric_key}_mean"] = policy_value
            row[f"policy_{metric_key}_sample_std"] = policy_subset_mean[
                metric_key
            ]["sample_std"]
            row[f"policy_{metric_key}_ci95_lower"] = policy_subset_mean[
                metric_key
            ]["ci95_t_lower"]
            row[f"policy_{metric_key}_ci95_upper"] = policy_subset_mean[
                metric_key
            ]["ci95_t_upper"]
            row[f"baseline_{metric_key}_mean"] = baseline_value
            row[f"baseline_{metric_key}_sample_std"] = baseline_mean[
                metric_key
            ]["sample_std"]
            row[f"baseline_{metric_key}_ci95_lower"] = baseline_mean[
                metric_key
            ]["ci95_t_lower"]
            row[f"baseline_{metric_key}_ci95_upper"] = baseline_mean[
                metric_key
            ]["ci95_t_upper"]
            row[f"policy_minus_baseline_{metric_key}"] = gap
        comparisons[method] = gaps
        comparison_rows.append(row)

    policy_by_regime = {
        regime: seed_aggregate(
            [row for row in policy_rows if str(row.get("regime")) == regime],
            "evaluation_training_seed",
        )
        for regime in sorted({str(row.get("regime")) for row in policy_rows})
    }
    policy_by_row_kind = {
        row_kind: seed_aggregate(
            [row for row in policy_rows if str(row.get("row_kind")) == row_kind],
            "evaluation_training_seed",
        )
        for row_kind in sorted({str(row.get("row_kind")) for row in policy_rows})
    }
    policy_seed_summary = seed_aggregate(policy_rows, "evaluation_training_seed")
    policy_preference = preference_metrics(preference_rows)
    baseline_preference = {
        method: preference_metrics(
            [
                row
                for row in baseline_preferences
                if str(row.get("method")) == method
            ]
        )
        for method in method_labels
    }

    seed_summary_rows = []
    for seed, seed_metrics in policy_seed_summary["by_seed"].items():
        seed_summary_rows.append({"training_seed": int(seed), **seed_metrics})

    def worst_key(row: Mapping[str, Any]) -> tuple[int, float, float]:
        feasible = truth(row.get("engineering_feasible"))
        utility = number(row.get("shared_pool_selection_score"))
        ld = number(row.get("ld"))
        return (
            1 if feasible else 0,
            utility if math.isfinite(utility) else -math.inf,
            ld if math.isfinite(ld) else -math.inf,
        )

    worst_rows = sorted(policy_rows, key=worst_key)[:30]
    worst_case_rows = [
        {
            "evaluation_training_seed": row.get("evaluation_training_seed"),
            "condition_id": row.get("condition_id"),
            "regime": row.get("regime"),
            "row_kind": row.get("row_kind"),
            "ld_weight": row.get("ld_weight"),
            "target_cl": row.get("target_cl"),
            "engineering_feasible": row.get("engineering_feasible"),
            "abs_cl_error_pct": row.get("abs_cl_error_pct"),
            "area_feasible": row.get("area_feasible"),
            "ld": row.get("ld"),
            "area_quality": row.get("area_quality"),
            "shared_pool_selection_score": row.get(
                "shared_pool_selection_score"
            ),
        }
        for row in worst_rows
    ]

    output_dir = protocol_path.parent / "final_report"
    output_dir.mkdir(parents=True, exist_ok=True)
    final_report_path = output_dir / "final_report.json"
    seed_csv_path = output_dir / "policy_seed_summary.csv"
    comparison_csv_path = output_dir / "baseline_comparison_summary.csv"
    worst_csv_path = output_dir / "worst_policy_cases.csv"
    if final_report_path.exists():
        raise SystemExit("The completed v9 combined final report is immutable")
    write_rows_csv(seed_csv_path, seed_summary_rows)
    write_rows_csv(comparison_csv_path, comparison_rows)
    write_rows_csv(worst_csv_path, worst_case_rows)

    policy_candidate_calls = sum(
        int(report["online_aero_budget"]["candidate_solver_calls"])
        for report in policy_reports.values()
    )
    policy_initialization_calls = sum(
        int(report["online_aero_budget"]["environment_initialization_aero_calls"])
        for report in policy_reports.values()
    )
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "purpose": "paper-facing untouched final blind report after all settings were frozen",
        "protocol_path": portable_path(protocol_path),
        "protocol_sha256": protocol_hash,
        "policy_full_final_set": {
            "training_seed_count": len(seeds),
            "condition_count_per_seed": int(protocol["sampling"]["condition_count"]),
            "selected_output_count": len(policy_rows),
            "overall": policy_seed_summary,
            "by_regime": policy_by_regime,
            "by_row_kind": policy_by_row_kind,
            "preference_response": policy_preference,
        },
        "fair_shared_baseline_subset": {
            "base_requirement_count": int(
                protocol["baseline_group_subset_selection"][
                    "base_requirement_count"
                ]
            ),
            "target_condition_count": len(subset),
            "policy": policy_subset_summary,
            "traditional_baselines": method_summaries,
            "policy_minus_baseline": comparisons,
            "traditional_preference_response": baseline_preference,
        },
        "aerodynamic_call_accounting": {
            "policy_online_candidate_calls_all_training_seeds": policy_candidate_calls,
            "policy_environment_initialization_calls_all_invocations": (
                policy_initialization_calls
            ),
            "policy_actual_online_calls_including_initialization": (
                policy_candidate_calls + policy_initialization_calls
            ),
            "policy_pretraining_estimated_calls": int(
                protocol["pretraining_budget"][
                    "estimated_total_training_aero_solver_calls"
                ]
            ),
            "traditional_optimizer_evaluations": int(
                baseline_report["actual_optimizer_function_evaluations"]
            ),
            "traditional_environment_initialization_calls": int(
                baseline_report["environment_initialization_aero_calls"]
            ),
            "traditional_postprocess_aero_calls": int(
                baseline_report["postprocess_aero_solver_calls"]
            ),
            "traditional_actual_calls_including_initialization": int(
                baseline_report["actual_total_aero_solver_calls"]
            ),
            "pretraining_and_online_costs_are_reported_separately": True,
        },
        "interpretation_guardrails": {
            "final_set_was_untouched_before_freezing": True,
            "policy_checkpoint_fixed_at_300000": True,
            "policy_budget_fixed_at_1000_calls_per_training_seed_per_pool": True,
            "candidate_pools_separate_across_training_seeds": True,
            "same_selector_used_for_policy_and_traditional_baselines": True,
            "no_post_hoc_condition_checkpoint_or_rollout_selection": True,
            "baseline_comparison_is_only_on_the_prefixed_three_pool_subset": True,
            "full_90_condition_policy_test_is_not_directly_compared_with_the_15_condition_baseline_subset": True,
        },
        "input_artifacts": {
            "policy_by_seed": policy_artifacts,
            "traditional_baseline_report": {
                "path": portable_path(baseline_report_path),
                "sha256": sha256_file(baseline_report_path),
            },
            "traditional_baseline_outputs": {
                "path": portable_path(baseline_outputs_path),
                "sha256": sha256_file(baseline_outputs_path),
            },
            "baseline_subset": {
                "path": portable_path(subset_path),
                "sha256": sha256_file(subset_path),
            },
        },
        "output_files": {
            path.name: {"path": portable_path(path), "sha256": sha256_file(path)}
            for path in (seed_csv_path, comparison_csv_path, worst_csv_path)
        },
    }
    write_json_atomic(final_report_path, report)
    print(f"V9 combined final report: {final_report_path}")
    overall = policy_seed_summary["across_seed"]
    print(
        "Policy mean L/D across training seeds: "
        f"{overall['mean_ld']['mean']:.4f} +/- "
        f"{overall['mean_ld']['sample_std']:.4f}"
    )
    print(
        "Policy engineering feasibility across training seeds: "
        f"{overall['engineering_feasible_rate']['mean']:.4f} +/- "
        f"{overall['engineering_feasible_rate']['sample_std']:.4f}"
    )
    for method, values in comparisons.items():
        gap = values["mean_ld"]["policy_minus_baseline"]
        print(f"Policy minus {method} mean L/D on shared subset: {gap:+.4f}")


if __name__ == "__main__":
    main()
