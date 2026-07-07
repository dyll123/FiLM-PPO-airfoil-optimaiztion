"""Train and evaluate conditional-policy design ablations.

The experiment keeps the condition pool, PPO hyperparameters, CST design
space, reward, and evaluation procedure fixed. Only the way requirement
information enters the PPO policy is changed:

1. Concat-PPO: the policy observes [state | condition] as a flat vector.
2. FiLM-PPO: the policy observes [state | condition] and modulates hidden
   features through FiLM layers.

Outputs are written under results/ablation_conditional_policy_design/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
from gymnasium.wrappers import RecordEpisodeStatistics
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train_rl import (  # noqa: E402
    EpisodeRewardHistoryCallback,
    build_concat_policy_kwargs,
    build_default_condition_pool,
    build_film_policy_kwargs,
    build_meta_test_conditions,
    build_ppo_model,
    evaluate_policy_once,
    make_env,
    progress_iter,
    summarize_reward_config,
    to_serializable,
)
from src.utils.plot_config import configure_publication_plots, save_publication_figure  # noqa: E402
from src.optimization.multi_objective_env import EpisodeCondition  # noqa: E402


ABLATION_DIR = ROOT / "results" / "ablation_conditional_policy_design"


METHODS = {
    "concat": {
        "label": "Concat-PPO",
        "include_condition": True,
        "injection": "flat_state_condition_concatenation",
    },
    "film": {
        "label": "FiLM-PPO",
        "include_condition": True,
        "injection": "feature_wise_linear_modulation",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Concat-PPO and FiLM-PPO conditional-policy ablations."
    )
    parser.add_argument(
        "--method",
        action="append",
        choices=sorted(METHODS),
        help="Method to run. Can be repeated. Default: all methods.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=200_000,
        help="Training timesteps per method. Use 500000 to match the current manuscript table.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--repeats", type=int, default=3, help="Evaluation repeats per condition.")
    parser.add_argument(
        "--stability-window",
        type=int,
        default=50,
        help="Episode window for moving-average episode training return and rolling return standard deviation.",
    )
    parser.add_argument(
        "--final-fraction",
        type=float,
        default=0.20,
        help="Fraction of final training episodes used for final episode-training-return statistics.",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Load existing ablation model checkpoints and only run evaluation.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Do not retrain a method when its ablation checkpoint already exists.",
    )
    parser.add_argument(
        "--include-meta-test",
        action="store_true",
        help="Also evaluate the unseen meta-test requirements after the seen training condition pool.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ABLATION_DIR),
        help="Directory for models, JSON, CSV, and manuscript-ready table outputs.",
    )
    return parser.parse_args()


def dump_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(to_serializable(data), handle, ensure_ascii=False, indent=2)


def write_csv(path: Path, rows: Sequence[Dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(to_serializable(row))


def model_base_path(output_dir: Path, method_key: str) -> Path:
    return output_dir / "models" / f"{method_key}_ppo"


def saved_model_exists(base_path: Path) -> bool:
    return base_path.exists() or base_path.with_suffix(".zip").exists()


def load_training_history(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, list) else []


def method_policy_kwargs(method_key: str, env) -> Dict:
    if method_key == "film":
        return build_film_policy_kwargs(env, features_dim=128, hidden_dim=128, pi_vf_hidden=(128, 128))
    if method_key == "concat":
        return build_concat_policy_kwargs(pi_vf_hidden=(128, 128))
    raise ValueError(f"Unknown method: {method_key}")


def make_method_env(
    method_key: str,
    condition_pool: Sequence[EpisodeCondition],
    sample_condition_on_reset: bool,
    training: bool,
):
    return make_env(
        condition_pool=condition_pool,
        sample_condition_on_reset=sample_condition_on_reset,
        training=training,
        include_condition_in_observation=bool(METHODS[method_key]["include_condition"]),
    )


def train_or_load_method(
    method_key: str,
    condition_pool: Sequence[EpisodeCondition],
    output_dir: Path,
    timesteps: int,
    seed: int,
    skip_training: bool,
    skip_existing: bool,
) -> tuple[PPO, Dict, List[Dict]]:
    base_path = model_base_path(output_dir, method_key)
    history_path = output_dir / f"{method_key}_training_history.json"
    setup_env = make_method_env(method_key, [condition_pool[0]], False, False)
    policy_kwargs = method_policy_kwargs(method_key, setup_env)

    metadata = {
        "method": METHODS[method_key]["label"],
        "method_key": method_key,
        "condition_injection": METHODS[method_key]["injection"],
        "include_condition_in_observation": METHODS[method_key]["include_condition"],
        "timesteps": int(timesteps),
        "seed": int(seed),
        "policy_kwargs": to_serializable(policy_kwargs),
        "reward_config": summarize_reward_config(setup_env),
    }

    if skip_training or (skip_existing and saved_model_exists(base_path)):
        if not saved_model_exists(base_path):
            raise FileNotFoundError(f"Missing checkpoint for {method_key}: {base_path}.zip")
        eval_env = make_method_env(method_key, [condition_pool[0]], False, False)
        model = PPO.load(str(base_path), env=eval_env)
        metadata["trained_now"] = False
        return model, metadata, load_training_history(history_path)

    train_env = DummyVecEnv(
        [
            lambda: Monitor(
                RecordEpisodeStatistics(
                    make_method_env(method_key, condition_pool, True, True)
                )
            )
        ]
    )
    model = build_ppo_model(
        train_env,
        policy_kwargs,
        learning_rate=1e-4,
        verbose=1,
        seed=seed,
        tensorboard_log=str(output_dir / "tensorboard"),
    )
    callback = EpisodeRewardHistoryCallback(protocol=METHODS[method_key]["label"], verbose=0)
    model.learn(total_timesteps=int(timesteps), callback=callback, progress_bar=True)
    base_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(base_path))

    metadata.update(
        {
            "trained_now": True,
            "episode_count": len(callback.episode_rewards),
            "mean_reward_last_100": float(np.mean(callback.episode_rewards[-100:]))
            if callback.episode_rewards
            else None,
            "best_training_episode_reward": float(np.max(callback.episode_rewards))
            if callback.episode_rewards
            else None,
        }
    )
    history = callback.history_snapshot()
    dump_json(history_path, history)
    return model, metadata, history


def best_design(result: Dict) -> Dict:
    return (
        result.get("reported_best_design")
        or result.get("best_feasible_design")
        or result.get("best_reward_design")
        or {}
    )


def evaluate_method(
    method_key: str,
    model: PPO,
    condition_list: Sequence[EpisodeCondition],
    split: str,
    repeats: int,
) -> List[Dict]:
    rows: List[Dict] = []
    for condition_index, condition in enumerate(
        progress_iter(condition_list, total=len(condition_list), desc=f"{METHODS[method_key]['label']} {split}")
    ):
        eval_env = make_method_env(method_key, [condition], False, False)
        for repeat in range(int(repeats)):
            result = evaluate_policy_once(
                model,
                eval_env,
                deterministic=True,
                reset_options={"condition": asdict(condition), "random_start": False},
            )
            design = best_design(result)
            rows.append(
                {
                    "method": METHODS[method_key]["label"],
                    "method_key": method_key,
                    "split": split,
                    "condition_index": int(condition_index),
                    "condition_name": condition.name,
                    "repeat": int(repeat),
                    "target_cl": float(condition.target_cl),
                    "ld_weight": float(condition.ld_ratio),
                    "area_weight": float(condition.area),
                    "area_min_ratio": float(condition.area_min_ratio),
                    "area_max_ratio": float(condition.area_max_ratio),
                    "episode_reward": float(result.get("episode_reward", math.nan)),
                    "selected_design_score": float(design.get("reward", math.nan)) if design else math.nan,
                    "ld_mean": float(design.get("ld_mean", math.nan)) if design else math.nan,
                    "cl_cruise": float(design.get("cl_cruise", math.nan)) if design else math.nan,
                    "cl_error_rel": float(design.get("cl_error_rel", math.nan)) if design else math.nan,
                    "abs_cl_error_rel": abs(float(design.get("cl_error_rel", math.nan))) if design else math.nan,
                    "q_area": float(design.get("q_area", math.nan)) if design else math.nan,
                    "area": float(design.get("area", math.nan)) if design else math.nan,
                    "feasible": bool(design.get("is_feasible_gate", False)) if design else False,
                    "final_source": result.get("final_output_source"),
                }
            )
    return rows


def finite_values(rows: Iterable[Dict], key: str) -> List[float]:
    values = []
    for row in rows:
        try:
            value = float(row.get(key, math.nan))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return values


def corrcoef(rows: Sequence[Dict], x_key: str, y_key: str) -> float | None:
    pairs = []
    for row in rows:
        try:
            x = float(row[x_key])
            y = float(row[y_key])
        except (TypeError, ValueError, KeyError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            pairs.append((x, y))
    if len(pairs) < 2:
        return None
    xs = np.asarray([p[0] for p in pairs], dtype=float)
    ys = np.asarray([p[1] for p in pairs], dtype=float)
    if float(np.std(xs)) <= 1e-12 or float(np.std(ys)) <= 1e-12:
        return None
    return float(np.corrcoef(xs, ys)[0, 1])


def summarize_rows(rows: Sequence[Dict]) -> List[Dict]:
    groups: Dict[tuple[str, str], List[Dict]] = {}
    for row in rows:
        groups.setdefault((row["method"], row["split"]), []).append(row)

    summary = []
    for (method, split), group in sorted(groups.items()):
        episode_rewards = finite_values(group, "episode_reward")
        design_scores = finite_values(group, "selected_design_score")
        ld_values = finite_values(group, "ld_mean")
        cl_errors = finite_values(group, "abs_cl_error_rel")
        q_area_values = finite_values(group, "q_area")
        feasible_values = [1.0 if row.get("feasible") else 0.0 for row in group]

        summary.append(
            {
                "method": method,
                "split": split,
                "condition_count": len({row["condition_name"] for row in group}),
                "run_count": len(group),
                "mean_episode_reward": mean(episode_rewards) if episode_rewards else None,
                "std_episode_reward": pstdev(episode_rewards) if len(episode_rewards) > 1 else 0.0,
                "mean_selected_design_score": mean(design_scores) if design_scores else None,
                "std_selected_design_score": pstdev(design_scores) if len(design_scores) > 1 else 0.0,
                "mean_ld": mean(ld_values) if ld_values else None,
                "std_ld": pstdev(ld_values) if len(ld_values) > 1 else 0.0,
                "mean_abs_cl_error_rel": mean(cl_errors) if cl_errors else None,
                "std_abs_cl_error_rel": pstdev(cl_errors) if len(cl_errors) > 1 else 0.0,
                "mean_q_area": mean(q_area_values) if q_area_values else None,
                "std_q_area": pstdev(q_area_values) if len(q_area_values) > 1 else 0.0,
                "feasibility_rate": mean(feasible_values) if feasible_values else None,
                "ld_weight_ld_correlation": corrcoef(group, "ld_weight", "ld_mean"),
                "area_weight_q_area_correlation": corrcoef(group, "area_weight", "q_area"),
            }
        )
    return summary


def target_tracking_rows(rows: Sequence[Dict], split: str = "seen_condition_pool") -> List[Dict]:
    groups: Dict[tuple[str, str, float], List[Dict]] = {}
    for row in rows:
        if row.get("split") != split:
            continue
        key = (row["method"], row["method_key"], round(float(row["target_cl"]), 10))
        groups.setdefault(key, []).append(row)

    out = []
    for (method, method_key, target_cl), group in sorted(groups.items()):
        achieved = finite_values(group, "cl_cruise")
        cl_errors = finite_values(group, "abs_cl_error_rel")
        out.append(
            {
                "method": method,
                "method_key": method_key,
                "split": split,
                "target_cl": float(target_cl),
                "mean_achieved_cl": mean(achieved) if achieved else None,
                "std_achieved_cl": pstdev(achieved) if len(achieved) > 1 else 0.0,
                "mean_abs_cl_error_percent": 100.0 * mean(cl_errors) if cl_errors else None,
                "run_count": len(group),
            }
        )
    return out


def plot_target_lift_tracking(rows: Sequence[Dict], output_dir: Path) -> None:
    source_rows = target_tracking_rows(rows, split="seen_condition_pool")
    fields = [
        "method",
        "method_key",
        "split",
        "target_cl",
        "mean_achieved_cl",
        "std_achieved_cl",
        "mean_abs_cl_error_percent",
        "run_count",
    ]
    write_csv(output_dir / "fig8_target_lift_tracking_source.csv", source_rows, fields)
    if not source_rows:
        return

    configure_publication_plots("aiaa")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style = {
        "Concat-PPO": {"color": "#0173B2", "marker": "o", "offset": -0.0008},
        "FiLM-PPO": {"color": "#DE8F05", "marker": "s", "offset": 0.0008},
    }

    target_values = [float(row["target_cl"]) for row in source_rows]
    achieved_values = [
        float(row["mean_achieved_cl"])
        for row in source_rows
        if row.get("mean_achieved_cl") is not None
    ]
    axis_values = target_values + achieved_values
    pad = max(0.003, 0.05 * (max(axis_values) - min(axis_values))) if axis_values else 0.003
    lo = min(axis_values) - pad
    hi = max(axis_values) + pad

    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#555555", linewidth=1.2, label="Ideal tracking")
    for method in ("Concat-PPO", "FiLM-PPO"):
        method_rows = [
            row for row in source_rows
            if row["method"] == method and row.get("mean_achieved_cl") is not None
        ]
        if not method_rows:
            continue
        spec = style[method]
        x = [float(row["target_cl"]) + spec["offset"] for row in method_rows]
        y = [float(row["mean_achieved_cl"]) for row in method_rows]
        yerr = [float(row.get("std_achieved_cl") or 0.0) for row in method_rows]
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt=spec["marker"],
            color=spec["color"],
            markerfacecolor=spec["color"],
            markeredgecolor="black",
            markeredgewidth=0.5,
            markersize=6,
            capsize=3,
            linestyle="none",
            label=method,
        )

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Target $C_l$")
    ax.set_ylabel(r"Achieved $C_l$")
    ax.set_title("Target-lift Tracking Comparison")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    save_publication_figure(fig, str(output_dir / "fig8_target_lift_tracking_comparison"), formats=("pdf", "png"))
    plt.close(fig)


def rolling_training_rows(training_histories: Dict[str, Sequence[Dict]], window: int) -> List[Dict]:
    window = max(1, int(window))
    rows: List[Dict] = []
    for method, history in training_histories.items():
        clean = []
        for index, item in enumerate(history, start=1):
            try:
                episode_return = float(item.get("reward"))
            except (TypeError, ValueError, AttributeError):
                continue
            if not math.isfinite(episode_return):
                continue
            clean.append(
                {
                    "episode": int(item.get("episode", index)),
                    "total_timesteps": int(item.get("total_timesteps", item.get("adaptation_steps", index))),
                    "episode_training_return": episode_return,
                }
            )
        clean.sort(key=lambda row: (row["total_timesteps"], row["episode"]))
        episode_returns = [row["episode_training_return"] for row in clean]
        for idx, item in enumerate(clean):
            start = max(0, idx - window + 1)
            values = episode_returns[start : idx + 1]
            rows.append(
                {
                    "method": method,
                    "episode": item["episode"],
                    "total_timesteps": item["total_timesteps"],
                    "episode_training_return": item["episode_training_return"],
                    "moving_average_episode_training_return": float(mean(values)),
                    "rolling_episode_training_return_std": float(pstdev(values)) if len(values) > 1 else 0.0,
                    "window": int(window),
                }
            )
    return rows


def plot_training_stability(training_histories: Dict[str, Sequence[Dict]], output_dir: Path, window: int) -> None:
    source_rows = rolling_training_rows(training_histories, window=window)
    fields = [
        "method",
        "episode",
        "total_timesteps",
        "episode_training_return",
        "moving_average_episode_training_return",
        "rolling_episode_training_return_std",
        "window",
    ]
    write_csv(output_dir / "fig9_training_stability_source.csv", source_rows, fields)
    if not source_rows:
        return

    configure_publication_plots("aiaa")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharex=False)
    style = {
        "Concat-PPO": {"color": "#0173B2"},
        "FiLM-PPO": {"color": "#DE8F05"},
    }

    for method in ("Concat-PPO", "FiLM-PPO"):
        method_rows = [row for row in source_rows if row["method"] == method]
        if not method_rows:
            continue
        method_rows.sort(key=lambda row: (row["total_timesteps"], row["episode"]))
        x = [row["total_timesteps"] for row in method_rows]
        axes[0].plot(
            x,
            [row["moving_average_episode_training_return"] for row in method_rows],
            color=style[method]["color"],
            linewidth=1.5,
            label=method,
        )
        axes[1].plot(
            x,
            [row["rolling_episode_training_return_std"] for row in method_rows],
            color=style[method]["color"],
            linewidth=1.5,
            label=method,
        )

    axes[0].set_title("(a) Moving-average episode training return")
    axes[0].set_xlabel("Training timesteps")
    axes[0].set_ylabel("Moving-average return")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].set_title("(b) Rolling return standard deviation")
    axes[1].set_xlabel("Training timesteps")
    axes[1].set_ylabel("Rolling return std.")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    fig.suptitle("Training Stability Comparison")
    fig.tight_layout()
    save_publication_figure(fig, str(output_dir / "fig9_training_stability_comparison"), formats=("pdf", "png"))
    plt.close(fig)


def final_episode_training_return_stats(history: Sequence[Dict], final_fraction: float) -> Dict:
    fraction = float(np.clip(final_fraction, 0.01, 1.0))
    clean = []
    for index, item in enumerate(history, start=1):
        try:
            reward = float(item.get("reward"))
        except (TypeError, ValueError, AttributeError):
            continue
        if not math.isfinite(reward):
            continue
        clean.append(
            {
                "episode": int(item.get("episode", index)),
                "total_timesteps": int(item.get("total_timesteps", item.get("adaptation_steps", index))),
                "reward": reward,
            }
        )
    clean.sort(key=lambda row: (row["total_timesteps"], row["episode"]))
    rewards = [row["reward"] for row in clean]
    if not rewards:
        return {
            "final_episode_training_return": None,
            "final_episode_training_return_std": None,
            "final_episode_count": 0,
            "final_fraction": fraction,
        }
    count = max(1, int(math.ceil(len(rewards) * fraction)))
    tail = rewards[-count:]
    return {
        "final_episode_training_return": float(mean(tail)),
        "final_episode_training_return_std": float(pstdev(tail)) if len(tail) > 1 else 0.0,
        "final_episode_count": int(len(tail)),
        "final_fraction": fraction,
    }


def quantitative_table_rows(
    eval_rows: Sequence[Dict],
    training_histories: Dict[str, Sequence[Dict]],
    final_fraction: float,
    split: str = "seen_condition_pool",
) -> List[Dict]:
    table_rows: List[Dict] = []
    for method in ("Concat-PPO", "FiLM-PPO"):
        method_rows = [
            row for row in eval_rows
            if row.get("method") == method and row.get("split") == split
        ]
        by_condition: Dict[str, List[Dict]] = {}
        for row in method_rows:
            by_condition.setdefault(str(row.get("condition_name", "")), []).append(row)

        condition_design_score_stds = []
        condition_design_score_means = []
        condition_ld_means = []
        condition_cl_error_means = []
        condition_area_means = []
        for condition_rows in by_condition.values():
            design_scores = finite_values(condition_rows, "selected_design_score")
            lds = finite_values(condition_rows, "ld_mean")
            cl_errors = finite_values(condition_rows, "abs_cl_error_rel")
            areas = finite_values(condition_rows, "area")
            condition_design_score_stds.append(pstdev(design_scores) if len(design_scores) > 1 else 0.0)
            if design_scores:
                condition_design_score_means.append(mean(design_scores))
            if lds:
                condition_ld_means.append(mean(lds))
            if cl_errors:
                condition_cl_error_means.append(mean(cl_errors))
            if areas:
                condition_area_means.append(mean(areas))

        final_stats = final_episode_training_return_stats(
            training_histories.get(method, []),
            final_fraction=final_fraction,
        )
        table_rows.append(
            {
                "method": method,
                "split": split,
                "condition_count": int(len(by_condition)),
                "final_fraction": final_stats["final_fraction"],
                "final_episode_count": final_stats["final_episode_count"],
                "final_episode_training_return": final_stats["final_episode_training_return"],
                "final_episode_training_return_std": final_stats["final_episode_training_return_std"],
                "mean_selected_design_score": mean(condition_design_score_means) if condition_design_score_means else None,
                "within_condition_design_score_std": (
                    mean(condition_design_score_stds) if condition_design_score_stds else None
                ),
                "mean_selected_ld": mean(condition_ld_means) if condition_ld_means else None,
                "mean_cl_error_percent": (
                    100.0 * mean(condition_cl_error_means)
                    if condition_cl_error_means
                    else None
                ),
                "mean_selected_area": mean(condition_area_means) if condition_area_means else None,
            }
        )
    return table_rows


def write_manuscript_table(
    path: Path,
    eval_rows: Sequence[Dict],
    training_histories: Dict[str, Sequence[Dict]],
    final_fraction: float,
) -> List[Dict]:
    fields = [
        "Method",
        "Final episode training return",
        "Final return std.",
        "Mean selected design score",
        "Within-condition design-score std.",
        "Mean selected L/D",
        "Mean Cl error (%)",
        "Mean selected Area",
    ]
    table_rows = quantitative_table_rows(
        eval_rows,
        training_histories,
        final_fraction=final_fraction,
        split="seen_condition_pool",
    )
    out_rows = []
    for row in table_rows:
        out_rows.append(
            {
                "Method": row["method"],
                "Final episode training return": format_scalar(row["final_episode_training_return"]),
                "Final return std.": format_scalar(row["final_episode_training_return_std"]),
                "Mean selected design score": format_scalar(row["mean_selected_design_score"]),
                "Within-condition design-score std.": format_scalar(row["within_condition_design_score_std"]),
                "Mean selected L/D": format_scalar(row["mean_selected_ld"]),
                "Mean Cl error (%)": format_scalar(row["mean_cl_error_percent"], digits=2),
                "Mean selected Area": format_scalar(row["mean_selected_area"], digits=6),
            }
        )
    write_csv(path, out_rows, fields)
    return table_rows


def row_for(summary_rows: Sequence[Dict], method: str, split: str) -> Dict | None:
    return next(
        (row for row in summary_rows if row.get("method") == method and row.get("split") == split),
        None,
    )


def metric_phrase(row: Dict | None) -> str:
    if not row:
        return "not available"
    design_score = format_scalar(row.get("mean_selected_design_score"))
    ld_value = format_scalar(row.get("mean_ld"))
    cl_error = format_scalar(100.0 * float(row.get("mean_abs_cl_error_rel") or 0.0), digits=2)
    q_area = format_scalar(row.get("mean_q_area"))
    feasible = format_percent(row.get("feasibility_rate"))
    return (
        f"selected design score={design_score}, L/D={ld_value}, "
        f"|C_l error|={cl_error}%, q_area={q_area}, feasibility={feasible}%"
    )


def write_manuscript_section(path: Path, summary_rows: Sequence[Dict]) -> None:
    film_seen = row_for(summary_rows, "FiLM-PPO", "seen_condition_pool")
    concat_seen = row_for(summary_rows, "Concat-PPO", "seen_condition_pool")

    text = f"""C. Ablation Study on Conditional Policy Design

To isolate the effect of FiLM-based conditional modulation, an ablation study was conducted between Concat-PPO and FiLM-PPO. Both policies used the same training condition pool, PPO hyperparameters, CST design space, reward formulation, aerodynamic evaluator, and evaluation protocol. The two variants also received the same requirement vector, including target lift coefficient, objective weights, and area bounds. The only difference was the condition-injection mechanism: Concat-PPO appended the condition vector directly to the state observation, whereas FiLM-PPO used the condition vector to modulate intermediate policy features through feature-wise affine transformations.

Figure 8 compares target-lift tracking for the two conditional-policy designs. The horizontal axis denotes the prescribed target lift coefficient, and the vertical axis denotes the achieved lift coefficient after optimization. The dashed diagonal line represents ideal tracking. Compared with Concat-PPO, FiLM-PPO is expected to place the optimized designs closer to the ideal line when feature-wise modulation provides a more effective use of the requirement vector.

Figure 9 further compares the training stability of Concat-PPO and FiLM-PPO. The moving-average episode training return shows whether either policy converges to a higher shaped-return level, while the rolling standard deviation of episode training return indicates the degree of training fluctuation. A higher moving-average episode training return together with a lower rolling standard deviation would indicate that the conditional modulation mechanism improves both optimization performance and learning stability.

The quantitative comparison is summarized in Table 5. On the condition pool, Concat-PPO achieves {metric_phrase(concat_seen)}, whereas FiLM-PPO achieves {metric_phrase(film_seen)}. Overall, the ablation directly tests whether feature-wise modulation is more suitable than simple input concatenation for requirement-aware airfoil optimization, especially in target tracking, objective-response behavior, and stable multi-condition policy learning.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def format_scalar(value, digits: int = 3) -> str:
    if value is None:
        return ""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def format_pm(mean_value, std_value, digits: int = 3) -> str:
    mean_text = format_scalar(mean_value, digits)
    std_text = format_scalar(std_value, digits)
    if not mean_text:
        return ""
    return f"{mean_text} +/- {std_text or '0.000'}"


def format_pm_percent(mean_value, std_value, digits: int = 2) -> str:
    if mean_value is None:
        return ""
    mean_pct = 100.0 * float(mean_value)
    std_pct = 100.0 * float(std_value or 0.0)
    return f"{mean_pct:.{digits}f} +/- {std_pct:.{digits}f}"


def format_percent(value, digits: int = 1) -> str:
    if value is None:
        return ""
    return f"{100.0 * float(value):.{digits}f}"


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_env = make_env(sample_condition_on_reset=False, training=False)
    baseline_target_cl = float(setup_env.baseline_cl)
    condition_pool = build_default_condition_pool(baseline_target_cl)
    meta_test_conditions = build_meta_test_conditions(baseline_target_cl) if args.include_meta_test else []
    method_keys = args.method or list(METHODS)

    all_metadata = []
    all_rows: List[Dict] = []
    training_histories: Dict[str, List[Dict]] = {}

    for method_offset, method_key in enumerate(method_keys):
        model, metadata, history = train_or_load_method(
            method_key=method_key,
            condition_pool=condition_pool,
            output_dir=output_dir,
            timesteps=int(args.timesteps),
            seed=int(args.seed + method_offset),
            skip_training=bool(args.skip_training),
            skip_existing=bool(args.skip_existing),
        )
        all_metadata.append(metadata)
        training_histories[METHODS[method_key]["label"]] = history

        all_rows.extend(
            evaluate_method(
                method_key,
                model,
                condition_pool,
                split="seen_condition_pool",
                repeats=int(args.repeats),
            )
        )
        if meta_test_conditions:
            all_rows.extend(
                evaluate_method(
                    method_key,
                    model,
                    meta_test_conditions,
                    split="unseen_meta_test",
                    repeats=int(args.repeats),
                )
            )

    summary_rows = summarize_rows(all_rows)

    row_fields = [
        "method",
        "method_key",
        "split",
        "condition_index",
        "condition_name",
        "repeat",
        "target_cl",
        "ld_weight",
        "area_weight",
        "area_min_ratio",
        "area_max_ratio",
        "episode_reward",
        "selected_design_score",
        "ld_mean",
        "cl_cruise",
        "cl_error_rel",
        "abs_cl_error_rel",
        "q_area",
        "area",
        "feasible",
        "final_source",
    ]
    summary_fields = [
        "method",
        "split",
        "condition_count",
        "run_count",
        "mean_episode_reward",
        "std_episode_reward",
        "mean_selected_design_score",
        "std_selected_design_score",
        "mean_ld",
        "std_ld",
        "mean_abs_cl_error_rel",
        "std_abs_cl_error_rel",
        "mean_q_area",
        "std_q_area",
        "feasibility_rate",
        "ld_weight_ld_correlation",
        "area_weight_q_area_correlation",
    ]
    quantitative_fields = [
        "method",
        "split",
        "condition_count",
        "final_fraction",
        "final_episode_count",
        "final_episode_training_return",
        "final_episode_training_return_std",
        "mean_selected_design_score",
        "within_condition_design_score_std",
        "mean_selected_ld",
        "mean_cl_error_percent",
        "mean_selected_area",
    ]

    dump_json(output_dir / "ablation_metadata.json", all_metadata)
    dump_json(output_dir / "ablation_raw_results.json", all_rows)
    dump_json(output_dir / "ablation_summary.json", summary_rows)
    write_csv(output_dir / "ablation_raw_results.csv", all_rows, row_fields)
    write_csv(output_dir / "ablation_summary.csv", summary_rows, summary_fields)
    plot_target_lift_tracking(all_rows, output_dir)
    plot_training_stability(training_histories, output_dir, window=int(args.stability_window))
    quantitative_rows = write_manuscript_table(
        output_dir / "table5_ablation_quantitative_comparison.csv",
        all_rows,
        training_histories,
        final_fraction=float(args.final_fraction),
    )
    write_csv(output_dir / "table5_ablation_quantitative_comparison_source.csv", quantitative_rows, quantitative_fields)
    dump_json(output_dir / "table5_ablation_quantitative_comparison.json", quantitative_rows)
    write_manuscript_table(
        output_dir / "table5_ablation_manuscript_table.csv",
        all_rows,
        training_histories,
        final_fraction=float(args.final_fraction),
    )
    write_manuscript_section(output_dir / "ablation_manuscript_section.md", summary_rows)

    print(f"Ablation outputs saved to {output_dir}")
    print("Figure 8: fig8_target_lift_tracking_comparison.pdf/png")
    print("Figure 9: fig9_training_stability_comparison.pdf/png")
    print(f"Table 5: table5_ablation_quantitative_comparison.csv (final fraction={float(args.final_fraction):.2f})")
    print("Manuscript section draft: ablation_manuscript_section.md")
    print("Raw runs: ablation_raw_results.csv")


if __name__ == "__main__":
    main()
