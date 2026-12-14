"""Evaluate one frozen v9 training seed on the untouched final blind set.

Run this script once for each of seeds 0, 1, and 2.  Candidate pools are
strictly separate across training seeds.  Each physical-requirement pool has a
hard candidate-generation cap fixed by protocol.json; the final rollout is
shortened when necessary so candidate calls never overshoot that cap.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Mapping, Sequence
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import evaluate_v8_shared_pool_final_test as v8
from scripts.generate_v9_final_blind_protocol import SCHEMA_VERSION
from src.optimization.continuous_benchmark import json_safe, sha256_file, write_json_atomic
from src.optimization.continuous_evaluation import resolve_checkpoint
from src.optimization.shared_candidate_pool import (
    DEFAULT_MAX_EPISODE_STEPS,
    PROPOSAL_LD_WEIGHTS,
    monotonicity_report,
    select_for_weights,
)
from src.optimization.shared_candidate_pool import (
    SCHEMA_VERSION as SELECTOR_SCHEMA_VERSION,
)
from src.optimization.v7_continuous_benchmark import (
    ROW_KIND_PREFERENCE,
    read_condition_csv,
    validate_condition_rows,
)
from src.optimization.v8_shared_pool_benchmark import unique_base_requirement_count
from train_rl import evaluate_policy_once, make_env


REPORT_SCHEMA_VERSION = "v9-final-policy-seed-report-v1"
MANIFEST_SCHEMA_VERSION = "v9-final-policy-seed-manifest-v1"


def rollout_seed(
    base_seed: int,
    pool_index: int,
    replicate: int,
    proposal_index: int,
    training_seed_index: int,
) -> int:
    return int(
        base_seed
        + pool_index * 1_000_000
        + replicate * 10_000
        + proposal_index * 100
        + training_seed_index
    )


def candidate_key(row: Mapping[str, Any]) -> tuple[str, int, float, int]:
    return (
        str(row["pool_id"]),
        int(row["training_seed"]),
        round(float(row["source_ld_weight"]), 12),
        int(row["rollout_replicate"]),
    )


def project_path(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def load_protocol(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        protocol = json.load(handle)
    if protocol.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported v9 final protocol: {protocol.get('schema_version')!r}")
    if protocol.get("status") != "frozen_before_final_blind_evaluation":
        raise ValueError("The v9 final protocol is not frozen")
    selector = protocol.get("frozen_shared_pool_selector") or {}
    if selector.get("schema_version") != SELECTOR_SCHEMA_VERSION:
        raise ValueError("Selector implementation differs from the frozen protocol")
    for filename, expected in (protocol.get("file_sha256") or {}).items():
        candidate = path.parent / filename
        actual = sha256_file(candidate)
        if actual != expected:
            raise RuntimeError(
                f"Frozen final-test file changed: {candidate}\n"
                f"expected {expected}\nactual   {actual}"
            )
    return protocol


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(json_safe(row), ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


def read_jsonl(path: Path) -> list[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise RuntimeError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def build_manifest(
    *,
    protocol_path: Path,
    conditions_path: Path,
    models_root: Path,
    seed: int,
    checkpoint_step: int,
    checkpoint: Path,
    protocol: Mapping[str, Any],
) -> Dict[str, Any]:
    frozen = protocol["frozen_candidate_generator"]
    actual_hash = sha256_file(checkpoint)
    expected_hash = str(frozen["checkpoint_sha256"][str(seed)])
    if actual_hash != expected_hash:
        raise RuntimeError(
            f"Seed {seed} checkpoint changed after protocol freezing:\n"
            f"expected {expected_hash}\nactual   {actual_hash}"
        )
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "protocol_path": portable_path(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "conditions_path": portable_path(conditions_path),
        "conditions_sha256": sha256_file(conditions_path),
        "models_root": portable_path(models_root),
        "training_seed": int(seed),
        "checkpoint_timestep": int(checkpoint_step),
        "checkpoint_path": portable_path(checkpoint),
        "checkpoint_sha256": actual_hash,
        "proposal_ld_weights": [float(value) for value in PROPOSAL_LD_WEIGHTS],
        "rollouts_per_proposal_pair_max": int(
            frozen["rollouts_per_proposal_pair_max"]
        ),
        "base_rollout_seed": int(frozen["base_rollout_seed"]),
        "deterministic": False,
        "random_start": False,
        "candidate_schedule": "shared pool -> replicate -> proposal weight",
        "candidate_pool_shared_across_target_weights": True,
        "candidate_pool_shared_across_training_seeds": False,
        "candidate_rule": "one predeclared best-design candidate per stochastic rollout",
        "intermediate_trajectory_candidates_eligible": False,
        "selector_schema_version": SELECTOR_SCHEMA_VERSION,
        "budget_overshoot_allowed": False,
    }


def summarize_preference(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not rows:
        return {
            "group_count": 0,
            "both_monotonic_rate": None,
            "ld_strict_endpoint_response_rate": None,
            "area_strict_endpoint_response_rate": None,
            "mean_distinct_selected_candidates": None,
        }

    def finite_average(key: str) -> float | None:
        values = []
        for row in rows:
            try:
                value = float(row.get(key))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values.append(value)
        return mean(values) if values else None

    return {
        "group_count": len(rows),
        "both_monotonic_rate": mean(bool(row["both_monotonic"]) for row in rows),
        "ld_strict_endpoint_response_rate": mean(
            bool(row["ld_strict_endpoint_response"]) for row in rows
        ),
        "area_strict_endpoint_response_rate": mean(
            bool(row["area_strict_endpoint_response"]) for row in rows
        ),
        "mean_distinct_selected_candidates": finite_average(
            "distinct_selected_candidates"
        ),
    }


def summarize_outputs(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    summary = v8.summarize_outputs(rows)

    def values(key: str) -> list[float]:
        output: list[float] = []
        for row in rows:
            try:
                value = float(row.get(key))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                output.append(value)
        return output

    ld_values = values("ld")
    utility_values = values("shared_pool_selection_score")
    area_values = values("area_quality")
    summary.update(
        {
            "mean_ld": mean(ld_values) if ld_values else None,
            "median_ld": median(ld_values) if ld_values else None,
            "mean_shared_pool_utility": (
                mean(utility_values) if utility_values else None
            ),
            "mean_area_quality": mean(area_values) if area_values else None,
        }
    )
    return summary


def grouped_outputs(
    rows: Sequence[Mapping[str, Any]], key: str
) -> Dict[str, Any]:
    return {
        str(value): summarize_outputs(
            [row for row in rows if str(row.get(key)) == str(value)]
        )
        for value in sorted({str(row.get(key)) for row in rows})
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="results/reviewer_revision_v9_markov_fix/final_blind_v9/protocol.json",
    )
    parser.add_argument(
        "--conditions",
        default=(
            "results/reviewer_revision_v9_markov_fix/final_blind_v9/"
            "final_blind_conditions.csv"
        ),
    )
    parser.add_argument("--models-root", default="models/reviewer_revision_v9_markov_fix")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint-step", type=int, default=300000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    protocol_path = project_path(args.protocol)
    conditions_path = project_path(args.conditions)
    models_root = project_path(args.models_root)
    protocol = load_protocol(protocol_path)
    frozen = protocol["frozen_candidate_generator"]
    frozen_seeds = [int(value) for value in frozen["training_seeds"]]
    seed = int(args.seed)
    if seed not in frozen_seeds:
        raise ValueError(f"--seed must be one of the frozen training seeds {frozen_seeds}")
    checkpoint_step = int(args.checkpoint_step)
    if checkpoint_step != int(frozen["checkpoint_timestep"]):
        raise ValueError(
            f"Protocol fixes checkpoint step at {frozen['checkpoint_timestep']}"
        )
    if tuple(float(value) for value in frozen["proposal_ld_weights"]) != tuple(
        float(value) for value in PROPOSAL_LD_WEIGHTS
    ):
        raise ValueError("Proposal weights differ from the frozen implementation")
    expected_conditions = (protocol_path.parent / "final_blind_conditions.csv").resolve()
    if conditions_path != expected_conditions:
        raise ValueError(f"Final evaluation must use the frozen file: {expected_conditions}")

    conditions = read_condition_csv(conditions_path)
    validate_condition_rows(conditions, expected_split="test")
    pools = v8.group_conditions(conditions)
    if len(pools) != unique_base_requirement_count(conditions):
        raise RuntimeError("Shared-pool grouping is inconsistent")
    expected_pool_count = int(protocol["sampling"]["shared_pool_count"])
    if len(pools) != expected_pool_count:
        raise RuntimeError(
            f"Expected {expected_pool_count} shared pools, found {len(pools)}"
        )

    checkpoint = resolve_checkpoint(models_root, seed, checkpoint_step)
    output_dir = protocol_path.parent / "policy_evaluation" / f"seed_{seed}"
    manifest_path = output_dir / "evaluation_manifest.json"
    progress_path = output_dir / "candidate_progress.jsonl"
    process_path = output_dir / "process_accounting.jsonl"
    candidates_path = output_dir / "candidate_rollouts.csv"
    selected_path = output_dir / "selected_outputs.csv"
    pools_path = output_dir / "pool_summary.csv"
    preference_path = output_dir / "preference_groups.csv"
    failures_path = output_dir / "selected_failures.csv"
    summary_path = output_dir / "blind_summary.json"
    outputs = (
        manifest_path,
        progress_path,
        process_path,
        candidates_path,
        selected_path,
        pools_path,
        preference_path,
        failures_path,
        summary_path,
    )
    if summary_path.exists():
        raise SystemExit(f"Completed seed-{seed} final evaluation is immutable")
    if any(path.exists() for path in outputs) and not args.resume:
        raise SystemExit(
            f"Seed-{seed} final outputs already exist. Continue only with --resume"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(
        protocol_path=protocol_path,
        conditions_path=conditions_path,
        models_root=models_root,
        seed=seed,
        checkpoint_step=checkpoint_step,
        checkpoint=checkpoint,
        protocol=protocol,
    )
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            if json.load(handle) != manifest:
                raise RuntimeError(
                    "Protocol, checkpoint, or evaluation settings changed after the run began"
                )
    else:
        write_json_atomic(manifest_path, manifest)

    candidate_rows = read_jsonl(progress_path) if args.resume else []
    for previous in candidate_rows:
        previous.pop("aero_calls", None)
    completed = {candidate_key(row) for row in candidate_rows}
    allowed_pool_ids = {pool_id for pool_id, _ in pools}
    for row in candidate_rows:
        if int(row.get("training_seed", -1)) != seed:
            raise RuntimeError("Candidate progress contains another training seed")
        if str(row.get("pool_id")) not in allowed_pool_ids:
            raise RuntimeError("Candidate progress contains an unknown shared pool")

    budget_per_pool = int(
        protocol["online_policy_budget"]["primary_budget_per_training_seed_per_shared_pool"]
    )
    max_replicates = int(frozen["rollouts_per_proposal_pair_max"])
    base_seed = int(frozen["base_rollout_seed"])
    needs_candidate_generation = any(
        sum(
            int(row.get("aero_solver_calls") or 0)
            for row in candidate_rows
            if str(row.get("pool_id")) == pool_id
        )
        < budget_per_pool - 1
        for pool_id, _ in pools
    )
    model = None
    env = None
    if needs_candidate_generation:
        model = v8.load_ppo_checkpoint(checkpoint, device=args.device)
        first_pool_id, first_members = pools[0]
        first_condition = v8.proposal_condition(
            first_members[0], PROPOSAL_LD_WEIGHTS[0], first_pool_id
        )
        configuration = protocol["training_configuration"]
        env = make_env(
            condition_pool=[first_condition],
            sample_condition_on_reset=False,
            training=False,
            reward_mode=str(configuration["reward_mode"]),
            design_score_quality_floor=float(
                configuration["design_score_quality_floor"]
            ),
            cl_gate_power=float(configuration["cl_gate_power"]),
            constraint_combination=str(configuration["constraint_combination"]),
            cl_violation_penalty=float(configuration["cl_violation_penalty"]),
            area_violation_penalty=float(configuration["area_violation_penalty"]),
        )
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError(
                f"Checkpoint/environment observation mismatch: "
                f"{model.observation_space.shape} != {env.observation_space.shape}"
            )
        invocation_id = uuid4().hex
        append_jsonl(
            process_path,
            {
                "invocation_id": invocation_id,
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "training_seed": seed,
                "resume": bool(args.resume),
                "environment_initialization_aero_calls": int(
                    env.aero_solver_call_count
                ),
            },
        )
    else:
        print("All candidate budgets are complete; rebuilding reports without XFOIL")

    for pool_index, (pool_id, members) in enumerate(pools):
        representative = members[0]
        existing_calls = sum(
            int(row.get("aero_solver_calls") or 0)
            for row in candidate_rows
            if str(row.get("pool_id")) == pool_id
        )
        if existing_calls > budget_per_pool:
            raise RuntimeError(f"{pool_id} already exceeds the frozen budget")
        if existing_calls >= budget_per_pool - 1:
            print(f"{pool_id}: frozen budget already reached ({existing_calls} calls)")
            continue
        for replicate in range(max_replicates):
            for proposal_index, proposal_weight in enumerate(PROPOSAL_LD_WEIGHTS):
                if existing_calls >= budget_per_pool - 1:
                    break
                key = (
                    pool_id,
                    seed,
                    round(float(proposal_weight), 12),
                    replicate,
                )
                if key in completed:
                    continue
                remaining = budget_per_pool - existing_calls
                if remaining < 2:
                    break
                stochastic_seed = rollout_seed(
                    base_seed,
                    pool_index,
                    replicate,
                    proposal_index,
                    frozen_seeds.index(seed),
                )
                assert model is not None and env is not None
                model.set_random_seed(stochastic_seed)
                env.action_space.seed(stochastic_seed)
                condition = v8.proposal_condition(
                    representative, proposal_weight, pool_id
                )
                calls_before = int(env.aero_solver_call_count)
                original_max_steps = int(env.max_steps)
                env.max_steps = min(DEFAULT_MAX_EPISODE_STEPS, remaining - 1)
                candidate_id = (
                    f"{pool_id}_seed{seed}_proposal{proposal_weight:.2f}_"
                    f"rep{replicate:03d}"
                )
                try:
                    result = evaluate_policy_once(
                        model,
                        env,
                        deterministic=False,
                        reset_options={
                            "condition": asdict(condition),
                            "random_start": False,
                        },
                    )
                    solver_calls = int(env.aero_solver_call_count) - calls_before
                    row = v8.candidate_row(
                        result=result,
                        representative=representative,
                        pool_id=pool_id,
                        proposal_ld_weight=proposal_weight,
                        seed=seed,
                        timestep=checkpoint_step,
                        checkpoint=checkpoint,
                        solver_calls=solver_calls,
                        initialization_calls=0,
                    )
                    row.update(termination_reason=result["termination_reason"],
                               terminated=result["terminated"], truncated=result["truncated"])
                    row["aero_calls"] = [result["reset_aero"]] + [
                        {k: step[k] for k in ("aero_valid", "aero_converged", "aero_failure_reason")}
                        for step in result["trajectory"]
                    ]
                except Exception as exc:
                    solver_calls = int(env.aero_solver_call_count) - calls_before
                    row = v8.candidate_error_row(
                        representative=representative,
                        pool_id=pool_id,
                        proposal_ld_weight=proposal_weight,
                        seed=seed,
                        timestep=checkpoint_step,
                        checkpoint=checkpoint,
                        solver_calls=solver_calls,
                        initialization_calls=0,
                        exc=exc,
                    )
                    print(f"  ERROR {candidate_id}: {row['evaluation_error']}")
                finally:
                    env.max_steps = original_max_steps
                if solver_calls <= 0:
                    raise RuntimeError(f"{candidate_id} consumed no aerodynamic call")
                if solver_calls > remaining:
                    raise RuntimeError(
                        f"{candidate_id} overshot remaining budget: {solver_calls}>{remaining}"
                    )
                row.update(
                    {
                        "condition_id": candidate_id,
                        "candidate_id": candidate_id,
                        "training_seed": seed,
                        "rollout_replicate": replicate,
                        "rollout_seed": stochastic_seed,
                        "schedule_index": (
                            replicate * len(PROPOSAL_LD_WEIGHTS) + proposal_index
                        ),
                        "deterministic": False,
                        "random_start": False,
                        "rollout_max_steps": min(
                            DEFAULT_MAX_EPISODE_STEPS, remaining - 1
                        ),
                        "budget_truncated_rollout": (
                            remaining - 1 < DEFAULT_MAX_EPISODE_STEPS
                        ),
                        "candidate_selection_rule": (
                            "one_predeclared_best_design_from_one_stochastic_rollout"
                        ),
                    }
                )
                append_jsonl(progress_path, row)
                # The JSONL preserves each call. Keep the selection tables compact.
                row.pop("aero_calls", None)
                candidate_rows.append(row)
                completed.add(key)
                existing_calls += solver_calls
                print(
                    f"{pool_id} calls={existing_calls:04d}/{budget_per_pool} "
                    f"proposal={proposal_weight:.2f} rep={replicate:02d} "
                    f"feasible={row.get('engineering_feasible', False)}"
                )
            if existing_calls >= budget_per_pool - 1:
                break
        if existing_calls < budget_per_pool - 1:
            raise RuntimeError(
                f"{pool_id} reached only {existing_calls}/{budget_per_pool} calls; "
                "the frozen rollout limit was insufficient"
            )

    candidate_rows = sorted(
        candidate_rows,
        key=lambda row: (str(row["pool_id"]), int(row["schedule_index"])),
    )
    v8.write_rows_csv(candidates_path, candidate_rows)

    selected_rows: list[Dict[str, Any]] = []
    pool_rows: list[Dict[str, Any]] = []
    preference_rows: list[Dict[str, Any]] = []
    for pool_id, members in pools:
        candidates = [
            row for row in candidate_rows if str(row.get("pool_id")) == pool_id
        ]
        calls_used = sum(int(row.get("aero_solver_calls") or 0) for row in candidates)
        if calls_used > budget_per_pool:
            raise RuntimeError(f"{pool_id} exceeds its frozen candidate budget")
        try:
            result = select_for_weights(
                candidates, [float(row["ld_weight"]) for row in members]
            )
            outputs = [
                v8.selected_output_row(condition, selection)
                for condition, selection in zip(members, result["selections"])
            ]
            for row in outputs:
                row["evaluation_training_seed"] = seed
                row["candidate_solver_calls_used_for_pool"] = calls_used
            selected_rows.extend(outputs)
            prepared = result["prepared_pool"]
            monotonic = monotonicity_report(result["selections"])
            pool_row = {
                "pool_id": pool_id,
                "training_seed": seed,
                "regime": members[0]["regime"],
                "row_kind": members[0]["row_kind"],
                "target_count": len(members),
                "candidate_solver_calls": calls_used,
                "candidate_count": len(candidates),
                "raw_candidate_count": prepared["raw_candidate_count"],
                "unique_candidate_count": prepared["unique_candidate_count"],
                "finite_aero_candidate_count": prepared["finite_aero_candidate_count"],
                "engineering_feasible_candidate_count": prepared[
                    "engineering_feasible_candidate_count"
                ],
                "pareto_candidate_count": len(prepared["pareto_candidates"]),
                "eligibility_rule_used": prepared["eligibility_rule_used"],
                **monotonic,
            }
            pool_rows.append(pool_row)
            if members[0]["row_kind"] == ROW_KIND_PREFERENCE:
                preference_rows.append(
                    {
                        "group_id": pool_id,
                        "training_seed": seed,
                        "regime": members[0]["regime"],
                        "extrapolated_variables": members[0].get(
                            "extrapolated_variables", ""
                        ),
                        **monotonic,
                    }
                )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            failed = [v8.failed_output_row(row, pool_id, exc) for row in members]
            for row in failed:
                row["evaluation_training_seed"] = seed
                row["candidate_solver_calls_used_for_pool"] = calls_used
            selected_rows.extend(failed)
            pool_rows.append(
                {
                    "pool_id": pool_id,
                    "training_seed": seed,
                    "regime": members[0]["regime"],
                    "row_kind": members[0]["row_kind"],
                    "target_count": len(members),
                    "candidate_solver_calls": calls_used,
                    "candidate_count": len(candidates),
                    "both_monotonic": False,
                    "selection_error": error_text,
                }
            )
            if members[0]["row_kind"] == ROW_KIND_PREFERENCE:
                preference_rows.append(
                    {
                        "group_id": pool_id,
                        "training_seed": seed,
                        "regime": members[0]["regime"],
                        "extrapolated_variables": members[0].get(
                            "extrapolated_variables", ""
                        ),
                        "ld_quality_nondecreasing": False,
                        "area_quality_nonincreasing": False,
                        "both_monotonic": False,
                        "ld_strict_endpoint_response": False,
                        "area_strict_endpoint_response": False,
                        "distinct_selected_candidates": 0,
                        "selection_error": error_text,
                    }
                )

    selected_rows = sorted(selected_rows, key=lambda row: str(row["condition_id"]))
    failures = [
        row
        for row in selected_rows
        if not bool(row.get("engineering_feasible", False))
    ]
    v8.write_rows_csv(selected_path, selected_rows)
    v8.write_rows_csv(pools_path, pool_rows)
    v8.write_rows_csv(preference_path, preference_rows)
    v8.write_rows_csv(failures_path, failures)

    candidate_calls = sum(
        int(row.get("aero_solver_calls") or 0) for row in candidate_rows
    )
    process_rows = read_jsonl(process_path)
    initialization_calls = sum(
        int(row.get("environment_initialization_aero_calls") or 0)
        for row in process_rows
    )
    per_pool_calls = {
        pool_id: sum(
            int(row.get("aero_solver_calls") or 0)
            for row in candidate_rows
            if str(row.get("pool_id")) == pool_id
        )
        for pool_id, _ in pools
    }
    if any(value > budget_per_pool for value in per_pool_calls.values()):
        raise RuntimeError("At least one pool exceeds the frozen budget")
    if any(value < budget_per_pool - 1 for value in per_pool_calls.values()):
        raise RuntimeError("At least one pool did not reach the frozen budget")
    expected_preference_groups = int(
        protocol["sampling"]["paired_preference_group_count"]
    )
    if len(preference_rows) != expected_preference_groups:
        raise RuntimeError(
            f"Expected {expected_preference_groups} preference groups, "
            f"found {len(preference_rows)}"
        )

    preference_by_regime = {
        regime: summarize_preference(
            [row for row in preference_rows if str(row["regime"]) == regime]
        )
        for regime in sorted({str(row["regime"]) for row in preference_rows})
    }
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "purpose": "untouched v9 final blind evaluation of one independent training seed",
        "protocol_path": portable_path(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "manifest_path": portable_path(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "training_seed": seed,
        "checkpoint_timestep": checkpoint_step,
        "overall_selected_outputs": summarize_outputs(selected_rows),
        "by_regime": grouped_outputs(selected_rows, "regime"),
        "by_row_kind": grouped_outputs(selected_rows, "row_kind"),
        "shared_pool_count": len(pool_rows),
        "candidate_rollout_count": len(candidate_rows),
        "candidate_generation_failures": sum(
            bool(row.get("evaluation_error")) for row in candidate_rows
        ),
        "selected_failure_count": len(failures),
        "preference": summarize_preference(preference_rows),
        "preference_by_regime": preference_by_regime,
        "online_aero_budget": {
            "candidate_solver_calls": candidate_calls,
            "candidate_budget_per_pool": budget_per_pool,
            "minimum_candidate_calls_over_pools": min(per_pool_calls.values()),
            "maximum_candidate_calls_over_pools": max(per_pool_calls.values()),
            "environment_initialization_aero_calls": initialization_calls,
            "resume_invocation_count": len(process_rows),
            "actual_total_aero_solver_calls": candidate_calls + initialization_calls,
            "candidate_budget_overshoot": False,
        },
        "reporting_guardrails": {
            "candidate_pools_shared_across_training_seeds": False,
            "checkpoint_or_rollout_post_selection": False,
            "final_conditions_used_for_method_tuning": False,
            "environment_initialization_calls_are_outside_candidate_pool_budget_but_reported": True,
        },
        "output_files": {
            path.name: {"path": portable_path(path), "sha256": sha256_file(path)}
            for path in (
                progress_path,
                process_path,
                candidates_path,
                selected_path,
                pools_path,
                preference_path,
                failures_path,
            )
        },
    }
    write_json_atomic(summary_path, report)
    overall = report["overall_selected_outputs"]
    print(f"\nSeed {seed} v9 final blind evaluation complete: {summary_path}")
    print(
        "Engineering feasibility: "
        f"{float(overall['engineering_feasible_rate']):.4f}"
    )
    mean_ld = overall.get("mean_ld")
    print(
        "Mean L/D: "
        + (f"{float(mean_ld):.4f}" if mean_ld is not None else "not available")
    )
    monotonic_rate = report["preference"]["both_monotonic_rate"]
    print(
        "Preference both-monotonic rate: "
        + (
            f"{float(monotonic_rate):.4f}"
            if monotonic_rate is not None
            else "not available"
        )
    )
    print(
        f"Candidate XFOIL calls: {candidate_calls}; "
        f"initialization calls: {initialization_calls}"
    )


if __name__ == "__main__":
    main()
