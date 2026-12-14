"""Evaluate three conditioning architectures on nine requirements, with 500 calls per pool.

Each architecture uses the same proposal schedule and rollout seeds. Only naturally
completed rollouts are eligible for selection. Each pool serves five preferences.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import evaluate_v9_final_blind as v9
from src.aerodynamics.aero_coefficients import get_solver
from src.optimization.conditional_policy import (
    POLICY_MODEL_NAMES,
    BetaOnlyExtractor,
    ConditionalFiLMExtractor,
    MatchedConcatExtractor,
)
from src.optimization.continuous_benchmark import json_safe, sha256_file, write_json_atomic
from src.optimization.sb3_checkpoint import load_ppo_checkpoint

CONDITIONS = ROOT / "configs" / "ablation_conditions.csv"
METHODS = {
    "neutral-film": ConditionalFiLMExtractor,
    "beta-only": BetaOnlyExtractor,
    "concat-matched": MatchedConcatExtractor,
}
SEEDS = (0, 1, 2)
STEP = 300_000
BUDGET = 500
BASE_SEED = 20260831
REPORT_WEIGHTS = (0.18, 0.34, 0.49, 0.66, 0.82)
# Registered indices are independent of the order in which pools are evaluated.
POOL_INDICES = {
    f"fn500_{label}_{i + 1:02d}": 78 + 3 * regime + i
    for regime, label in enumerate(("interp", "single", "joint"))
    for i in range(3)
}
ENV_OPTIONS = dict(
    reward_mode="tchebycheff", design_score_quality_floor=0.5, cl_gate_power=2.0,
    constraint_combination="additive", cl_violation_penalty=25.0, area_violation_penalty=25.0,
)


def read_pools():
    rows = v9.read_condition_csv(CONDITIONS)
    v9.validate_condition_rows(rows, expected_split="test")
    pools = v9.v8.group_conditions(rows)
    if len(pools) != 9 or {g for g, _ in pools} != set(POOL_INDICES):
        raise ValueError("Expected the nine registered physical requirements")
    for group, members in pools:
        if tuple(r["ld_weight"] for r in members) != REPORT_WEIGHTS:
            raise ValueError(f"Unexpected reporting preferences for {group}")
        if len({r["target_cl"] for r in members}) != 1:
            raise ValueError(f"Inconsistent target lift in {group}")
    return pools


def checkpoint_path(root, method, seed):
    filename = f"{POLICY_MODEL_NAMES[method]}_{STEP}_steps.zip"
    return root / method / f"seed_{seed}" / "checkpoints" / filename


def identity(method, seed, group, index):
    rep, proposal = divmod(index, len(v9.PROPOSAL_LD_WEIGHTS))
    if rep >= 24:
        raise RuntimeError(f"Proposal schedule exhausted for {group}")
    weight = v9.PROPOSAL_LD_WEIGHTS[proposal]
    return dict(
        method=method, training_seed=seed, checkpoint_timestep=STEP, pool_id=group,
        candidate_id=f"{group}_seed{seed}_proposal{weight:.2f}_rep{rep:03d}",
        source_ld_weight=weight, schedule_index=index, rollout_replicate=rep,
        rollout_seed=v9.rollout_seed(BASE_SEED, POOL_INDICES[group], rep, proposal, seed),
    )


def propose(model, env, checkpoint, member, meta, remaining):
    """Keep the natural 40-step time limit even at the budget boundary."""
    group, weight = meta["pool_id"], meta["source_ld_weight"]
    condition = v9.v8.proposal_condition(member, weight, group)
    model.set_random_seed(meta["rollout_seed"])
    env.action_space.seed(meta["rollout_seed"])
    before = env.aero_solver_call_count
    result = v9.evaluate_policy_once(
        model, env, deterministic=False, max_aero_calls=remaining,
        reset_options={"condition": asdict(condition), "random_start": False},
    )
    calls = env.aero_solver_call_count - before
    steps = result["trajectory"]
    complete = result["prefix_complete"]
    if calls != 1 + len(steps) or calls > remaining or (not complete and calls != remaining):
        raise RuntimeError(f"Unexpected XFOIL call count for {meta['candidate_id']}")
    row = {}
    if complete:
        row = v9.v8.candidate_row(
            result=result, representative=member, pool_id=group, proposal_ld_weight=weight,
            seed=meta["training_seed"], timestep=STEP, checkpoint=Path(checkpoint.name),
            solver_calls=calls, initialization_calls=0,
        )
    row.update(
        meta, condition_id=group, deterministic=False, prefix_complete=complete,
        selection_rule="maximum_trained_design_score_in_one_stochastic_rollout" if complete else None,
        candidate_selection_rule="completed_stochastic_rollouts_only",
        aero_solver_calls=calls, rollout_steps=len(steps),
        invalid_aero_steps=sum(not step["aero_valid"] for step in steps),
        reset_aero=result["reset_aero"], trajectory=steps,
        termination_reason=result["termination_reason"],
        terminated=result.get("terminated"), truncated=result.get("truncated"),
    )
    return json_safe(row)


def read_progress(path, method, seed):
    """Validate the recorded prefix before reusing any of its calls."""
    records = {group: [] for group in POOL_INDICES}
    used = dict.fromkeys(records, 0)
    for row in v9.read_jsonl(path):
        group = row["pool_id"]
        expected = identity(method, seed, group, len(records[group]))
        calls = row["aero_solver_calls"]
        used[group] += calls
        if (any(row.get(k) != v for k, v in expected.items())
                or type(calls) is not int or calls != 1 + len(row["trajectory"])
                or used[group] > BUDGET or type(row["prefix_complete"]) is not bool
                or (not row["prefix_complete"] and used[group] != BUDGET)):
            raise ValueError(f"Inconsistent rollout history: {path}, {group}")
        records[group].append(row)
    return records, used


def select_pool(method, seed, group, members, records):
    total = sum(r["aero_solver_calls"] for r in records)
    if total != BUDGET:
        raise ValueError(f"{group} used {total} of {BUDGET} calls")
    eligible = [r for r in records if r["prefix_complete"]]
    used = sum(r["aero_solver_calls"] for r in eligible)
    try:
        choices = v9.select_for_weights(eligible, REPORT_WEIGHTS)["selections"]
    except ValueError as exc:
        if "no aerodynamic candidate with finite qualities" not in str(exc):
            raise
        choices = [{} for _ in members]
    common = dict(method=method, seed=seed, group_id=group, regime=members[0]["regime"])
    pool = dict(**common, total_candidate_calls=total, candidate_solver_calls=used,
                excluded_boundary_calls=total - used, completed_rollouts=len(eligible))
    selections = [
        dict(**common, condition_id=target["condition_id"], budget=BUDGET, calls=used,
             target_ld_weight=target["ld_weight"], target_cl=target["target_cl"],
             area_target_ratio=target["area_target_ratio"], candidate_id=chosen.get("candidate_id"),
             feasible=bool(chosen.get("engineering_feasible", False)),
             eligibility=chosen.get("shared_pool_eligibility_rule", "no_finite_candidate"),
             cl=chosen.get("cl"), cd=chosen.get("cd"), ld=chosen.get("ld"),
             utility=chosen.get("shared_pool_selection_score"), cst_parameters=chosen.get("params"))
        for target, chosen in zip(members, choices, strict=True)
    ]
    return pool, selections


def call_rows(records):
    for row in records:
        for i, step in enumerate([row["reset_aero"], *row["trajectory"]]):
            yield dict(
                method=row["method"], seed=row["training_seed"], group_id=row["pool_id"],
                candidate_id=row["candidate_id"], rollout_seed=row["rollout_seed"],
                prefix_complete=row["prefix_complete"], action_step=i,
                call_role="action" if i else "reset", xfoil_calls=1,
                aero_valid=step["aero_valid"], aero_converged=step["aero_converged"],
                aero_failure_reason=step["aero_failure_reason"],
            )


def evaluate_arm(folder, pools, checkpoint, method, seed):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "candidate_progress.jsonl"
    records, used = read_progress(path, method, seed)
    if any(n < BUDGET for n in used.values()):
        model = load_ppo_checkpoint(checkpoint, device="cpu")
        if (type(model.policy.features_extractor) is not METHODS[method]
                or model.seed != seed or model.num_timesteps != STEP):
            raise ValueError(f"Unexpected architecture, seed or training step: {checkpoint}")
        solver = get_solver()
        if solver.preferred != "xfoil" or not solver.solvers.get("xfoil") or solver.allow_surrogate:
            raise RuntimeError("This evaluation requires XFOIL with surrogate fallback disabled")
        group, members = pools[0]
        first = v9.v8.proposal_condition(members[0], v9.PROPOSAL_LD_WEIGHTS[0], group)
        env = v9.make_env(condition_pool=[first], sample_condition_on_reset=False, **ENV_OPTIONS)
        try:
            if (len(env.cruise_alphas) != 1 or env.max_steps != v9.DEFAULT_MAX_EPISODE_STEPS
                    or model.observation_space.shape != env.observation_space.shape
                    or model.action_space.shape != env.action_space.shape):
                raise ValueError("Environment does not match the registered evaluation")
            v9.append_jsonl(folder / "process_accounting.jsonl", dict(
                method=method, seed=seed, environment_initialization_aero_calls=env.aero_solver_call_count,
            ))
            for group, members in pools:
                while used[group] < BUDGET:
                    meta = identity(method, seed, group, len(records[group]))
                    row = propose(model, env, checkpoint, members[0], meta, BUDGET - used[group])
                    v9.append_jsonl(path, row)
                    records[group].append(row)
                    used[group] += row["aero_solver_calls"]
                print(f"{method} seed {seed} {group} completed {used[group]} calls", flush=True)
        finally:
            env.close()
    selections, summaries, calls = [], [], []
    for group, members in pools:
        summary, selected = select_pool(method, seed, group, members, records[group])
        summaries.append(summary)
        selections.extend(selected)
        calls.extend(call_rows(records[group]))
    v9.v8.write_rows_csv(folder / "xfoil_evaluations.csv", calls)
    return summaries, selections


def paired_summary(selections):
    """Keep a missing selection visible and never average a reduced subset."""
    output = []
    for seed in SEEDS:
        for regime in sorted({r["regime"] for r in selections}) + ["overall"]:
            row = dict(seed=seed, regime=regime)
            for method in METHODS:
                group = [r for r in selections if r["seed"] == seed and r["method"] == method
                         and (regime == "overall" or r["regime"] == regime)]
                if len(group) != (45 if regime == "overall" else 15):
                    raise ValueError(f"Unpaired results for {method}, seed {seed}, {regime}")
                row[f"{method}_feasible"] = sum(r["feasible"] for r in group)
                for key in ("ld", "utility"):
                    values = [r[key] for r in group]
                    row[f"{method}_{key}"] = mean(values) if None not in values else None
            output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue a matching recorded run")
    args = parser.parse_args()
    pools = read_pools()
    out = args.results_root / "conditioning_500"
    protocol = out / "protocol.json"
    checkpoints = {(m, s): checkpoint_path(args.models_root, m, s) for m in METHODS for s in SEEDS}
    for p in checkpoints.values():
        if not p.is_file():
            raise SystemExit(f"Missing trained checkpoint: {p}")
    plan = dict(
        budget=BUDGET, checkpoint_step=STEP, seeds=list(SEEDS), pool_indices=POOL_INDICES,
        base_rollout_seed=BASE_SEED, proposal_ld_weights=list(v9.PROPOSAL_LD_WEIGHTS),
        report_ld_weights=list(REPORT_WEIGHTS), environment=ENV_OPTIONS,
        conditions_sha256=sha256_file(CONDITIONS), evaluator_sha256=sha256_file(Path(__file__)),
        checkpoint_sha256={f"{m}/seed_{s}": sha256_file(p) for (m, s), p in checkpoints.items()},
    )
    if args.resume:
        if not protocol.is_file() or json.loads(protocol.read_bytes()) != plan:
            raise SystemExit("Cannot resume: missing or mismatched evaluation protocol")
    else:
        if out.exists():
            raise SystemExit(f"Output already exists: {out}. Use --resume or another results root.")
        out.mkdir(parents=True)
        write_json_atomic(protocol, plan)
    pool_rows, selected = [], []
    for (method, seed), checkpoint in checkpoints.items():
        summaries, choices = evaluate_arm(out / method / f"seed_{seed}", pools, checkpoint, method, seed)
        pool_rows.extend(summaries)
        selected.extend(choices)
    paired = paired_summary(selected)
    for name, rows in (("pool_summary", pool_rows), ("selected_outputs", selected), ("paired_by_seed", paired)):
        v9.v8.write_rows_csv(out / f"{name}.csv", rows)
    print(f"Saved {len(selected)} selections from {len(pool_rows)} candidate pools in {out}")


if __name__ == "__main__":
    main()
