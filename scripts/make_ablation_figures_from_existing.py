"""Build manuscript ablation figures from existing saved results only.

This script does not load PPO checkpoints and does not call XFOIL. It merges
the Concat-PPO ablation evaluation with the existing FiLM-PPO evaluation from
the main conditional-policy experiment.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
RESULTS = ROOT / "results"
ABLATION = RESULTS / "ablation_conditional_policy_design"
OUT = RESULTS / "paper_figures"
OVERLEAF = WORKSPACE / "Computers_Fluids_LaTeX_Source_Overleaf_fast"

COLORS = {
    "Concat-PPO": "#2F6F9F",
    "FiLM-PPO": "#D97706",
}


def safe_float(value, default=float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def finite(values):
    return [float(v) for v in values if math.isfinite(safe_float(v))]


def load_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def best_design(run: dict) -> dict:
    for key in (
        "reported_best_design",
        "best_selection_design",
        "best_feasible_design",
        "best_reward_design",
        "final_objectives",
        "final_design",
    ):
        value = run.get(key)
        if isinstance(value, dict) and value:
            return value
    return {}


def concat_eval_rows() -> list[dict]:
    rows = []
    for row in load_csv_rows(ABLATION / "ablation_raw_results.csv"):
        if row.get("method") != "Concat-PPO" or row.get("split") != "seen_condition_pool":
            continue
        rows.append(
            {
                "method": "Concat-PPO",
                "condition_name": row.get("condition_name", ""),
                "target_cl": safe_float(row.get("target_cl")),
                "episode_reward": safe_float(row.get("episode_reward")),
                "selected_design_score": safe_float(row.get("selected_design_score")),
                "ld_mean": safe_float(row.get("ld_mean")),
                "cl_cruise": safe_float(row.get("cl_cruise")),
                "abs_cl_error_rel": safe_float(row.get("abs_cl_error_rel")),
                "q_area": safe_float(row.get("q_area")),
                "area": safe_float(row.get("area")),
                "feasible": str(row.get("feasible", "")).strip().lower() == "true",
            }
        )
    return rows


def film_eval_rows() -> list[dict]:
    path = RESULTS / "conditional_policy_evaluation.json"
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    rows = []
    for item in data:
        condition = item.get("condition") or {}
        runs = item.get("runs") or []
        if not runs:
            runs = [item]
        for run_index, run in enumerate(runs):
            design = best_design(run)
            rows.append(
                {
                    "method": "FiLM-PPO",
                    "condition_name": condition.get("name", f"condition_{len(rows) + 1}"),
                    "target_cl": safe_float(condition.get("target_cl", run.get("target_cl"))),
                    "episode_reward": safe_float(run.get("episode_reward", item.get("mean_episode_reward"))),
                    "selected_design_score": safe_float(design.get("reward", design.get("reward_unclipped"))),
                    "ld_mean": safe_float(design.get("ld_mean", run.get("best_ld"))),
                    "cl_cruise": safe_float(design.get("cl_cruise")),
                    "abs_cl_error_rel": abs(safe_float(design.get("cl_error_rel"))),
                    "q_area": safe_float(design.get("q_area")),
                    "area": safe_float(design.get("area")),
                    "feasible": bool(design.get("is_feasible_gate", False)),
                    "repeat": run_index,
                }
            )
    return rows


def load_concat_training() -> list[dict]:
    with (ABLATION / "concat_training_history.json").open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    out = []
    for index, row in enumerate(rows, start=1):
        reward = safe_float(row.get("reward"))
        if math.isfinite(reward):
            out.append(
                {
                    "method": "Concat-PPO",
                    "episode": int(row.get("episode", index)),
                    "total_timesteps": int(row.get("total_timesteps", row.get("adaptation_steps", index))),
                    "episode_training_return": reward,
                }
            )
    return out


def load_film_training() -> list[dict]:
    with (RESULTS / "training_history.json").open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    rewards = data.get("episode_rewards") or []
    lengths = data.get("episode_lengths") or []
    out = []
    total = 0
    for index, reward in enumerate(rewards, start=1):
        if index - 1 < len(lengths):
            total += int(lengths[index - 1])
        else:
            total += 1
        reward = safe_float(reward)
        if math.isfinite(reward):
            out.append(
                {
                    "method": "FiLM-PPO",
                    "episode": index,
                    "total_timesteps": int(total),
                    "episode_training_return": reward,
                }
            )
    return out


def rolling_training_rows(rows: list[dict], window: int = 50) -> list[dict]:
    out = []
    for method in ("Concat-PPO", "FiLM-PPO"):
        method_rows = [row for row in rows if row["method"] == method]
        method_rows.sort(key=lambda row: (row["total_timesteps"], row["episode"]))
        rewards = [row["episode_training_return"] for row in method_rows]
        for index, row in enumerate(method_rows):
            start = max(0, index - window + 1)
            values = rewards[start : index + 1]
            out.append(
                {
                    "method": method,
                    "episode": row["episode"],
                    "total_timesteps": row["total_timesteps"],
                    "episode_training_return": row["episode_training_return"],
                    "moving_average_episode_training_return": mean(values),
                    "rolling_episode_training_return_std": pstdev(values) if len(values) > 1 else 0.0,
                    "window": window,
                }
            )
    return out


def aggregate_target_tracking(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], round(row["target_cl"], 6))].append(row)
    out = []
    for (method, target_cl), group in sorted(groups.items()):
        achieved = finite(row["cl_cruise"] for row in group)
        errors = finite(row["abs_cl_error_rel"] for row in group)
        if not achieved:
            continue
        out.append(
            {
                "method": method,
                "target_cl": target_cl,
                "mean_achieved_cl": mean(achieved),
                "std_achieved_cl": pstdev(achieved) if len(achieved) > 1 else 0.0,
                "mean_abs_cl_error_percent": 100.0 * mean(errors) if errors else float("nan"),
                "run_count": len(group),
            }
        )
    return out


def configure_plots() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "legend.frameon": False,
        }
    )


def save_figure(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")


def plot_fig8(rows: list[dict]) -> list[dict]:
    source_rows = aggregate_target_tracking(rows)
    fields = [
        "method",
        "target_cl",
        "mean_achieved_cl",
        "std_achieved_cl",
        "mean_abs_cl_error_percent",
        "run_count",
    ]
    write_csv(OUT / "fig08_ablation_target_lift_tracking_source.csv", source_rows, fields)

    configure_plots()
    fig, ax = plt.subplots(figsize=(3.4, 2.65))
    values = [row["target_cl"] for row in source_rows] + [row["mean_achieved_cl"] for row in source_rows]
    lo = min(values) - 0.004
    hi = max(values) + 0.004
    ax.plot([lo, hi], [lo, hi], color="#5F6368", lw=1.0, ls="--", label="Ideal")
    offsets = {"Concat-PPO": -0.0007, "FiLM-PPO": 0.0007}
    markers = {"Concat-PPO": "o", "FiLM-PPO": "s"}
    for method in ("Concat-PPO", "FiLM-PPO"):
        method_rows = [row for row in source_rows if row["method"] == method]
        x = [row["target_cl"] + offsets[method] for row in method_rows]
        y = [row["mean_achieved_cl"] for row in method_rows]
        yerr = [row["std_achieved_cl"] for row in method_rows]
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt=markers[method],
            ms=4.8,
            capsize=2.5,
            lw=1.0,
            color=COLORS[method],
            markerfacecolor=COLORS[method],
            markeredgecolor="black",
            markeredgewidth=0.35,
            label=method,
        )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Target $C_l$")
    ax.set_ylabel(r"Achieved $C_l$")
    ax.grid(True, color="#E5E7EB", lw=0.55)
    ax.legend(loc="upper left")
    fig.tight_layout()
    save_figure(fig, OUT / "fig08_ablation_target_lift_tracking")
    plt.close(fig)
    return source_rows


def downsample(rows: list[dict], max_points: int = 1800) -> list[dict]:
    if len(rows) <= max_points:
        return rows
    index = np.linspace(0, len(rows) - 1, max_points).round().astype(int)
    return [rows[int(i)] for i in index]


def plot_fig9(training_rows: list[dict]) -> list[dict]:
    source_rows = rolling_training_rows(training_rows, window=50)
    fields = [
        "method",
        "episode",
        "total_timesteps",
        "episode_training_return",
        "moving_average_episode_training_return",
        "rolling_episode_training_return_std",
        "window",
    ]
    write_csv(OUT / "fig09_ablation_training_stability_source.csv", source_rows, fields)

    configure_plots()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.55), sharex=True)
    for method in ("Concat-PPO", "FiLM-PPO"):
        rows = [row for row in source_rows if row["method"] == method]
        rows.sort(key=lambda row: row["total_timesteps"])
        rows = downsample(rows)
        x = [row["total_timesteps"] / 1000.0 for row in rows]
        axes[0].plot(
            x,
            [row["moving_average_episode_training_return"] for row in rows],
            color=COLORS[method],
            lw=1.15,
            label=method,
        )
        axes[1].plot(
            x,
            [row["rolling_episode_training_return_std"] for row in rows],
            color=COLORS[method],
            lw=1.15,
            label=method,
        )
    axes[0].set_ylabel("Moving-average return")
    axes[1].set_ylabel("Rolling return std.")
    for ax in axes:
        ax.set_xlabel(r"Training timesteps ($10^3$)")
        ax.grid(True, color="#E5E7EB", lw=0.55)
        ax.set_xlim(left=0)
    axes[0].text(0.02, 0.95, "(a)", transform=axes[0].transAxes, va="top", ha="left", fontweight="bold")
    axes[1].text(0.02, 0.95, "(b)", transform=axes[1].transAxes, va="top", ha="left", fontweight="bold")
    axes[0].legend(loc="lower right")
    fig.tight_layout(w_pad=2.0)
    save_figure(fig, OUT / "fig09_ablation_training_stability")
    plt.close(fig)
    return source_rows


def binned_training_summary(training_rows: list[dict], bin_width: int = 25_000) -> list[dict]:
    rows = []
    for method in ("Concat-PPO", "FiLM-PPO"):
        method_rows = [row for row in training_rows if row["method"] == method]
        if not method_rows:
            continue
        max_step = max(row["total_timesteps"] for row in method_rows)
        bins = list(range(0, int(max_step) + bin_width, bin_width))
        for left, right in zip(bins[:-1], bins[1:]):
            values = [
                row["episode_training_return"]
                for row in method_rows
                if left <= row["total_timesteps"] < right
            ]
            values = finite(values)
            if not values:
                continue
            rows.append(
                {
                    "method": method,
                    "bin_start": left,
                    "bin_end": right,
                    "bin_center": 0.5 * (left + right),
                    "mean_return": mean(values),
                    "std_return": pstdev(values) if len(values) > 1 else 0.0,
                    "q25_return": float(np.percentile(values, 25)),
                    "median_return": float(np.percentile(values, 50)),
                    "q75_return": float(np.percentile(values, 75)),
                    "count": len(values),
                }
            )
    return rows


def plot_fig9_binned(training_rows: list[dict]) -> list[dict]:
    rows = binned_training_summary(training_rows, bin_width=25_000)
    fields = [
        "method",
        "bin_start",
        "bin_end",
        "bin_center",
        "mean_return",
        "std_return",
        "q25_return",
        "median_return",
        "q75_return",
        "count",
    ]
    write_csv(OUT / "fig09_ablation_binned_training_summary_source.csv", rows, fields)

    configure_plots()
    fig, ax = plt.subplots(figsize=(4.2, 2.75))
    for method in ("Concat-PPO", "FiLM-PPO"):
        method_rows = [row for row in rows if row["method"] == method]
        method_rows.sort(key=lambda row: row["bin_center"])
        x = np.asarray([row["bin_center"] / 1000.0 for row in method_rows], dtype=float)
        median = np.asarray([row["median_return"] for row in method_rows], dtype=float)
        q25 = np.asarray([row["q25_return"] for row in method_rows], dtype=float)
        q75 = np.asarray([row["q75_return"] for row in method_rows], dtype=float)
        ax.plot(x, median, color=COLORS[method], lw=1.4, label=method)
        ax.fill_between(x, q25, q75, color=COLORS[method], alpha=0.18, linewidth=0)
    ax.set_xlabel(r"Training timesteps ($10^3$)")
    ax.set_ylabel("Episode training return")
    ax.grid(True, color="#E5E7EB", lw=0.55)
    ax.legend(loc="lower right")
    ax.set_xlim(left=0)
    fig.tight_layout()
    save_figure(fig, OUT / "fig09_ablation_binned_training_summary")
    plt.close(fig)
    return rows


def final_stage_stats(training_rows: list[dict], fraction: float = 0.2) -> list[dict]:
    rows = []
    for method in ("Concat-PPO", "FiLM-PPO"):
        method_rows = [row for row in training_rows if row["method"] == method]
        method_rows.sort(key=lambda row: (row["total_timesteps"], row["episode"]))
        values = finite(row["episode_training_return"] for row in method_rows)
        count = max(1, int(math.ceil(len(values) * fraction))) if values else 0
        tail = values[-count:] if count else []
        rows.append(
            {
                "method": method,
                "final_fraction": fraction,
                "episode_count": count,
                "mean_return": mean(tail) if tail else float("nan"),
                "median_return": float(np.percentile(tail, 50)) if tail else float("nan"),
                "q25_return": float(np.percentile(tail, 25)) if tail else float("nan"),
                "q75_return": float(np.percentile(tail, 75)) if tail else float("nan"),
                "std_return": pstdev(tail) if len(tail) > 1 else 0.0,
            }
        )
    return rows


def plot_fig9_final_stage(training_rows: list[dict]) -> list[dict]:
    rows = final_stage_stats(training_rows, fraction=0.2)
    fields = [
        "method",
        "final_fraction",
        "episode_count",
        "mean_return",
        "median_return",
        "q25_return",
        "q75_return",
        "std_return",
    ]
    write_csv(OUT / "fig09_ablation_final_stage_summary_source.csv", rows, fields)

    configure_plots()
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.55))
    methods = ["Concat-PPO", "FiLM-PPO"]
    x = np.arange(len(methods))
    width = 0.58

    means = [next(row for row in rows if row["method"] == method)["mean_return"] for method in methods]
    q25 = [next(row for row in rows if row["method"] == method)["q25_return"] for method in methods]
    q75 = [next(row for row in rows if row["method"] == method)["q75_return"] for method in methods]
    stds = [next(row for row in rows if row["method"] == method)["std_return"] for method in methods]

    axes[0].bar(x, means, color=[COLORS[m] for m in methods], width=width, edgecolor="#222222", linewidth=0.45)
    axes[0].errorbar(
        x,
        means,
        yerr=[
            np.asarray(means) - np.asarray(q25),
            np.asarray(q75) - np.asarray(means),
        ],
        fmt="none",
        ecolor="#222222",
        elinewidth=0.8,
        capsize=3,
    )
    axes[0].set_ylabel("Final-stage return")
    axes[0].set_xticks(x, methods, rotation=0)
    axes[0].grid(True, axis="y", color="#E5E7EB", lw=0.55)

    axes[1].bar(x, stds, color=[COLORS[m] for m in methods], width=width, edgecolor="#222222", linewidth=0.45)
    axes[1].set_ylabel("Final-stage return std.")
    axes[1].set_xticks(x, methods, rotation=0)
    axes[1].grid(True, axis="y", color="#E5E7EB", lw=0.55)

    axes[0].text(0.02, 0.96, "(a)", transform=axes[0].transAxes, va="top", ha="left", fontweight="bold")
    axes[1].text(0.02, 0.96, "(b)", transform=axes[1].transAxes, va="top", ha="left", fontweight="bold")
    fig.tight_layout(w_pad=1.8)
    save_figure(fig, OUT / "fig09_ablation_final_stage_summary")
    plt.close(fig)
    return rows


def plot_fig9_compact_recommended(training_rows: list[dict]) -> None:
    binned_rows = binned_training_summary(training_rows, bin_width=25_000)
    final_rows = final_stage_stats(training_rows, fraction=0.2)
    write_csv(
        OUT / "fig09_ablation_compact_recommended_source.csv",
        [
            {
                **row,
                "source": "binned_training",
            }
            for row in binned_rows
        ],
        [
            "source",
            "method",
            "bin_start",
            "bin_end",
            "bin_center",
            "mean_return",
            "std_return",
            "q25_return",
            "median_return",
            "q75_return",
            "count",
        ],
    )
    write_csv(
        OUT / "fig09_ablation_compact_recommended_final_stage_source.csv",
        final_rows,
        [
            "method",
            "final_fraction",
            "episode_count",
            "mean_return",
            "median_return",
            "q25_return",
            "q75_return",
            "std_return",
        ],
    )

    configure_plots()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.55), gridspec_kw={"width_ratios": [1.55, 1.0]})
    for method in ("Concat-PPO", "FiLM-PPO"):
        method_rows = [row for row in binned_rows if row["method"] == method]
        method_rows.sort(key=lambda row: row["bin_center"])
        x = np.asarray([row["bin_center"] / 1000.0 for row in method_rows], dtype=float)
        median = np.asarray([row["median_return"] for row in method_rows], dtype=float)
        q25 = np.asarray([row["q25_return"] for row in method_rows], dtype=float)
        q75 = np.asarray([row["q75_return"] for row in method_rows], dtype=float)
        axes[0].plot(x, median, color=COLORS[method], lw=1.35, label=method)
        axes[0].fill_between(x, q25, q75, color=COLORS[method], alpha=0.16, linewidth=0)
    axes[0].set_xlabel(r"Training timesteps ($10^3$)")
    axes[0].set_ylabel("Episode training return")
    axes[0].grid(True, color="#E5E7EB", lw=0.55)
    axes[0].set_xlim(left=0)
    axes[0].legend(loc="lower right")

    methods = ["Concat-PPO", "FiLM-PPO"]
    x = np.arange(len(methods))
    stds = [next(row for row in final_rows if row["method"] == method)["std_return"] for method in methods]
    axes[1].bar(x, stds, color=[COLORS[m] for m in methods], width=0.58, edgecolor="#222222", linewidth=0.45)
    axes[1].set_ylabel("Final-stage return std.")
    axes[1].set_xticks(x, methods, rotation=0)
    axes[1].grid(True, axis="y", color="#E5E7EB", lw=0.55)
    axes[1].set_ylim(0, max(stds) * 1.18)

    axes[0].text(0.02, 0.96, "(a)", transform=axes[0].transAxes, va="top", ha="left", fontweight="bold")
    axes[1].text(0.04, 0.96, "(b)", transform=axes[1].transAxes, va="top", ha="left", fontweight="bold")
    fig.tight_layout(w_pad=1.8)
    save_figure(fig, OUT / "fig09_ablation_compact_recommended")
    plt.close(fig)


def final_return_std(training_rows: list[dict], method: str, fraction: float = 0.2) -> float:
    values = [row["episode_training_return"] for row in training_rows if row["method"] == method]
    values = finite(values)
    if not values:
        return float("nan")
    count = max(1, int(math.ceil(len(values) * fraction)))
    tail = values[-count:]
    return pstdev(tail) if len(tail) > 1 else 0.0


def make_table5(eval_rows: list[dict], training_rows: list[dict]) -> list[dict]:
    rows = []
    for method in ("Concat-PPO", "FiLM-PPO"):
        group = [row for row in eval_rows if row["method"] == method]
        rows.append(
            {
                "Model": method,
                "Reward": mean(finite(row["selected_design_score"] for row in group)),
                "L/D": mean(finite(row["ld_mean"] for row in group)),
                "C_l error (%)": 100.0 * mean(finite(row["abs_cl_error_rel"] for row in group)),
                "Feasibility (%)": 100.0 * mean([1.0 if row["feasible"] else 0.0 for row in group]),
                "Reward std.": final_return_std(training_rows, method),
            }
        )
    write_csv(
        OUT / "table05_ablation_results.csv",
        rows,
        ["Model", "Reward", "L/D", "C_l error (%)", "Feasibility (%)", "Reward std."],
    )

    with (OUT / "table05_ablation_results.md").open("w", encoding="utf-8") as handle:
        handle.write("| Model | Reward | L/D | C_l error (%) | Feasibility (%) | Reward std. |\n")
        handle.write("|---|---:|---:|---:|---:|---:|\n")
        for row in rows:
            handle.write(
                f"| {row['Model']} | {row['Reward']:.3f} | {row['L/D']:.3f} | "
                f"{row['C_l error (%)']:.2f} | {row['Feasibility (%)']:.1f} | {row['Reward std.']:.3f} |\n"
            )

    with (OUT / "table05_ablation_results.tex").open("w", encoding="utf-8") as handle:
        handle.write("\\begin{tabular}{lccccc}\n")
        handle.write("\\toprule\n")
        handle.write("Model & Reward & $L/D$ & $C_l$ error (\\%) & Feasibility (\\%) & Reward std. \\\\\n")
        handle.write("\\midrule\n")
        for row in rows:
            handle.write(
                f"{row['Model']} & {row['Reward']:.3f} & {row['L/D']:.3f} & "
                f"{row['C_l error (%)']:.2f} & {row['Feasibility (%)']:.1f} & {row['Reward std.']:.3f} \\\\\n"
            )
        handle.write("\\bottomrule\n")
        handle.write("\\end{tabular}\n")

    configure_plots()
    headers = ["Model", "Reward", "L/D", r"$C_l$ error (%)", "Feasibility (%)", "Reward std."]
    cell_text = [
        [
            row["Model"],
            f"{row['Reward']:.3f}",
            f"{row['L/D']:.3f}",
            f"{row['C_l error (%)']:.2f}",
            f"{row['Feasibility (%)']:.1f}",
            f"{row['Reward std.']:.3f}",
        ]
        for row in rows
    ]
    fig, ax = plt.subplots(figsize=(6.8, 1.25))
    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        colLabels=headers,
        cellLoc="center",
        colLoc="center",
        loc="center",
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#303030")
        cell.set_linewidth(0.55 if row in (0, len(cell_text)) else 0.35)
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#F2F4F7")
        else:
            cell.set_facecolor("#FFFFFF")
    save_figure(fig, OUT / "table05_ablation_results")
    plt.close(fig)
    return rows


def copy_to_overleaf() -> None:
    if not OVERLEAF.exists():
        return
    mapping = {
        OUT / "fig08_ablation_target_lift_tracking.pdf": OVERLEAF / "fig08_ablation_target_lift_tracking.pdf",
        OUT / "fig08_ablation_target_lift_tracking.png": OVERLEAF / "fig08_ablation_target_lift_tracking.png",
        OUT / "fig09_ablation_training_stability.pdf": OVERLEAF / "fig09_ablation_training_stability.pdf",
        OUT / "fig09_ablation_training_stability.png": OVERLEAF / "fig09_ablation_training_stability.png",
        OUT / "fig09_ablation_binned_training_summary.pdf": OVERLEAF / "fig09_ablation_binned_training_summary.pdf",
        OUT / "fig09_ablation_binned_training_summary.png": OVERLEAF / "fig09_ablation_binned_training_summary.png",
        OUT / "fig09_ablation_final_stage_summary.pdf": OVERLEAF / "fig09_ablation_final_stage_summary.pdf",
        OUT / "fig09_ablation_final_stage_summary.png": OVERLEAF / "fig09_ablation_final_stage_summary.png",
        OUT / "fig09_ablation_compact_recommended.pdf": OVERLEAF / "fig09_ablation_compact_recommended.pdf",
        OUT / "fig09_ablation_compact_recommended.png": OVERLEAF / "fig09_ablation_compact_recommended.png",
        OUT / "table05_ablation_results.tex": OVERLEAF / "table05_ablation_results.tex",
        OUT / "table05_ablation_results.csv": OVERLEAF / "table05_ablation_results.csv",
        OUT / "table05_ablation_results.png": OVERLEAF / "table05_ablation_results.png",
    }
    for source, target in mapping.items():
        if source.exists():
            shutil.copy2(source, target)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    eval_rows = concat_eval_rows() + film_eval_rows()
    training_rows = load_concat_training() + load_film_training()
    write_csv(
        OUT / "table05_ablation_merged_eval_source.csv",
        eval_rows,
        [
            "method",
            "condition_name",
            "target_cl",
            "episode_reward",
            "selected_design_score",
            "ld_mean",
            "cl_cruise",
            "abs_cl_error_rel",
            "q_area",
            "area",
            "feasible",
        ],
    )
    plot_fig8(eval_rows)
    plot_fig9(training_rows)
    plot_fig9_binned(training_rows)
    plot_fig9_final_stage(training_rows)
    plot_fig9_compact_recommended(training_rows)
    table_rows = make_table5(eval_rows, training_rows)
    copy_to_overleaf()
    print("Ablation figures and table created from existing saved data only.")
    for row in table_rows:
        print(
            f"{row['Model']}: Reward={row['Reward']:.3f}, L/D={row['L/D']:.3f}, "
            f"Cl error={row['C_l error (%)']:.2f}%, Feasibility={row['Feasibility (%)']:.1f}%, "
            f"Reward std.={row['Reward std.']:.3f}"
        )


if __name__ == "__main__":
    main()
