import argparse
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from gymnasium.wrappers import RecordEpisodeStatistics
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.optimization.conditional_policy import (
    POLICY_MODEL_NAMES,
    BetaOnlyExtractor,
    build_beta_policy_kwargs,
    build_concat_policy_kwargs,
    build_film_policy_kwargs,
    build_matched_concat_policy_kwargs,
    initialize_neutral_film,
)
from src.optimization.multi_objective_env import EpisodeCondition, MultiObjectiveAirfoilEnv, ObjectiveWeights
from src.optimization.selection import (
    DEFAULT_Q_AREA_SELECTION_FLOOR,
    best_design_from_result,
    constrained_ld_selection_components,
    result_selection_components,
    result_selection_score,
)
from src.optimization.sb3_checkpoint import load_ppo_checkpoint
from src.utils.plot_config import configure_publication_plots, save_publication_figure


try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


def to_serializable(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_serializable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def progress_iter(iterable, total: Optional[int] = None, desc: Optional[str] = None, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, total=total, desc=desc, **kwargs)


def collect_aero_fields(objectives: Dict) -> Dict:
    """Keep a missing solver flag distinct from a reported failure."""
    metadata = objectives.get("aero_metadata") or []
    flags = [item.get("converged") for item in metadata]
    converged = None
    if any(flag is False for flag in flags):
        converged = False
    elif flags and all(flag is True for flag in flags):
        converged = True
    return {
        "aero_valid": objectives.get("aero_valid"),
        "aero_converged": converged,
        "aero_failure_reason": objectives.get("aero_failure_reason") or None,
    }


def termination_reason(terminated: bool, truncated: bool) -> str:
    if terminated and truncated:
        return "no_improvement_and_step_limit"
    if truncated:
        return "step_limit"
    if terminated:
        return "no_improvement"
    return "running"


class TrainingLoggerCallback(BaseCallback):
    def __init__(self, eval_env: MultiObjectiveAirfoilEnv, eval_condition: EpisodeCondition, eval_freq: int = 10000, verbose: int = 0):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_condition = eval_condition
        self.eval_freq = eval_freq
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.eval_history: List[Dict] = []
        self.episode_audit: List[Dict] = []
        self._episode_calls: Dict[int, List[Dict]] = {}

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for index, info in enumerate(infos):
            calls = self._episode_calls.setdefault(index, [])
            if "reset_aero_objectives" in info:
                calls.append(collect_aero_fields(info["reset_aero_objectives"]))
            calls.append(collect_aero_fields(info.get("objectives", {})))
            if "episode" in info:
                self.episode_rewards.append(float(info["episode"]["r"]))
                self.episode_lengths.append(int(info["episode"]["l"]))
                self.episode_audit.append({
                    "condition": info.get("condition", {}).get("name"),
                    "end_step": int(self.num_timesteps),
                    "termination_reason": termination_reason(info.get("terminated"), info.get("truncated")),
                    "calls_including_reset": len(calls),
                    "valid": [item["aero_valid"] for item in calls],
                    "converged": [item["aero_converged"] for item in calls],
                    "failure_reasons": {str(i): item["aero_failure_reason"]
                                        for i, item in enumerate(calls) if item["aero_failure_reason"]},
                })
                del self._episode_calls[index]

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            result = evaluate_policy_once(
                self.model,
                self.eval_env,
                deterministic=True,
                reset_options={"condition": asdict(self.eval_condition), "random_start": False},
            )
            result["timesteps"] = int(self.num_timesteps)
            self.eval_history.append(to_serializable(result))
            best_design = result["reported_best_design"]
            if self.verbose > 0 and best_design is not None:
                print(
                    f"[Eval @ {self.num_timesteps}] "
                    f"episode_return={result['episode_reward']:.4f}, "
                    f"best_step_reward={best_design['reward']:.4f}, "
                    f"weighted_sum={best_design['weighted_sum']:.4f}, "
                    f"gate={best_design['gate_total']:.4f}, "
                    f"L/D={best_design['ld_mean']:.3f}, "
                    f"Area={best_design['area']:.6f}, "
                    f"target_Cl={best_design['target_cl']:.4f}"
                )
        return True


class EpisodeRewardHistoryCallback(BaseCallback):
    def __init__(self, protocol: str, verbose: int = 0):
        super().__init__(verbose)
        self.protocol = protocol
        self.episode_history: List[Dict] = []
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self._start_num_timesteps: Optional[int] = None

    def _on_training_start(self) -> None:
        if self._start_num_timesteps is None:
            self._start_num_timesteps = int(self.model.num_timesteps)

    def _on_step(self) -> bool:
        if self._start_num_timesteps is None:
            self._start_num_timesteps = int(self.num_timesteps)

        adaptation_steps = int(max(0, self.num_timesteps - self._start_num_timesteps))
        infos = self.locals.get("infos", [])
        for info in infos:
            episode = info.get("episode") if isinstance(info, dict) else None
            if not episode:
                continue
            reward = float(episode["r"])
            length = int(episode["l"])
            self.episode_rewards.append(reward)
            self.episode_lengths.append(length)
            self.episode_history.append(
                {
                    "protocol": self.protocol,
                    "episode": int(len(self.episode_history) + 1),
                    "adaptation_steps": adaptation_steps,
                    "total_timesteps": int(self.num_timesteps),
                    "reward": reward,
                    "length": length,
                }
            )
        return True

    def history_snapshot(self) -> List[Dict]:
        return [dict(row) for row in self.episode_history]

    def history_since(self, start_index: int) -> List[Dict]:
        return [dict(row) for row in self.episode_history[int(start_index):]]

    def summary(self, start_index: int = 0) -> Dict:
        rows = self.episode_history[int(start_index):]
        rewards = [float(row["reward"]) for row in rows]
        return {
            "episode_count": int(len(rows)),
            "mean_episode_reward": float(np.mean(rewards)) if rewards else None,
            "last_episode_reward": float(rewards[-1]) if rewards else None,
            "best_episode_reward": float(np.max(rewards)) if rewards else None,
        }


def build_condition_pool(
    baseline_target_cl: float,
    weight_pairs: Optional[Sequence[Sequence[float]]] = None,
    target_cl_scale_factors: Sequence[float] = (0.92, 0.96, 1.00, 1.04, 1.08),
    area_ratio_pairs: Sequence[Sequence[float]] = ((1.00, 1.02), (1.01, 1.03), (1.02, 1.04)),
) -> List[EpisodeCondition]:
    if weight_pairs is None:
        weight_pairs = (
            (0.90, 0.10),
            (0.70, 0.30),
            (0.50, 0.50),
            (0.30, 0.70),
            (0.10, 0.90),
        )

    pool: List[EpisodeCondition] = []
    for cl_scale in target_cl_scale_factors:
        for ld_ratio, area_ratio in weight_pairs:
            for area_min_ratio, area_max_ratio in area_ratio_pairs:
                pool.append(
                    EpisodeCondition(
                        target_cl=float(baseline_target_cl * cl_scale),
                        ld_ratio=float(ld_ratio),
                        area=float(area_ratio),
                        area_min_ratio=float(area_min_ratio),
                        area_max_ratio=float(area_max_ratio),
                        name=(
                            f"cl{cl_scale:.2f}_w{ld_ratio:.2f}_{area_ratio:.2f}"
                            f"_a{area_min_ratio:.3f}_{area_max_ratio:.3f}"
                        ),
                    )
                )
    return pool


def build_default_condition_pool(baseline_target_cl: float) -> List[EpisodeCondition]:
    # Preference-identifiable grid: 9 target-Cl levels x 5 weight pairs x
    # 3 target-area requirements = 135 conditions.
    return build_condition_pool(
        baseline_target_cl=baseline_target_cl,
        weight_pairs=[
            (0.90, 0.10),
            (0.70, 0.30),
            (0.50, 0.50),
            (0.30, 0.70),
            (0.10, 0.90),
        ],
        target_cl_scale_factors=(0.96, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.04),
        area_ratio_pairs=((1.00, 1.02), (1.01, 1.03), (1.02, 1.04)),
    )


def select_default_eval_condition(condition_pool: Sequence[EpisodeCondition], baseline_target_cl: float) -> EpisodeCondition:
    return next(
        cond
        for cond in condition_pool
        if abs(cond.target_cl - baseline_target_cl) < 1e-9
        and abs(cond.ld_ratio - 0.50) < 1e-9
        and abs(cond.area - 0.50) < 1e-9
        and abs(cond.area_min_ratio - 1.01) < 1e-9
        and abs(cond.area_max_ratio - 1.03) < 1e-9
    )


def make_env(
    weights: Optional[ObjectiveWeights] = None,
    condition_pool: Optional[Sequence[EpisodeCondition | Dict]] = None,
    sample_condition_on_reset: Optional[bool] = None,
    training: bool = False,
    include_condition_in_observation: bool = True,
    area_reward_objective_cap: Optional[float] = None,
    reward_mode: str = "weighted-sum",
    q_area_constraint_floor: float = DEFAULT_Q_AREA_SELECTION_FLOOR,
    design_score_quality_floor: float = 0.50,
    constraint_combination: str = "multiplicative",
    cl_violation_penalty: float = 25.0,
    area_violation_penalty: float = 25.0,
    cl_gate_power: float = 2.0,
    action_scale: float = 0.005,
    random_start: bool = False,
    reset_noise_scale: float = 0.0,
) -> MultiObjectiveAirfoilEnv:
    return MultiObjectiveAirfoilEnv(
        weights=weights or ObjectiveWeights(ld_ratio=0.7, area=0.3),
        cst_order=6,
        pareto_tracking=True,
        retain_solution_history=not training,
        gamma_cl=1.0,
        cl_gate_power=cl_gate_power,
        cl_gate_min=0.05,
        cl_tolerance_rel=0.02,
        area_min_ratio=1.01,
        area_max_ratio=1.03,
        area_score_scale=1.00,
        area_gate_min=0.05,
        area_reward_low=30.0,
        area_reward_high=50.0,
        area_reward_outside_max=25.0,
        area_reward_inside_gamma=2.0,
        area_reward_objective_cap=area_reward_objective_cap,
        reward_mode=reward_mode,
        q_area_constraint_floor=q_area_constraint_floor,
        alpha_ld=1.0,
        alpha_area=1.0,
        design_score_quality_floor=design_score_quality_floor,
        constraint_combination=constraint_combination,
        cl_violation_penalty=cl_violation_penalty,
        area_violation_penalty=area_violation_penalty,
        design_alpha_index=0,
        max_steps=40,
        max_pareto_size=300,
        add_pareto_bonus=False,
        condition_pool=condition_pool,
        sample_condition_on_reset=sample_condition_on_reset,
        balanced_condition_sampling=bool(training),
        include_condition_in_observation=include_condition_in_observation,
        param_margin=0.08,
        action_scale=action_scale,
        random_start=random_start,
        reset_noise_scale=reset_noise_scale,
    )


def summarize_reward_config(env: MultiObjectiveAirfoilEnv) -> Dict:
    return {
        "action_space": {
            "normalized_low": float(env.action_space.low[0]),
            "normalized_high": float(env.action_space.high[0]),
            "physical_action_scale": float(env.action_scale),
            "random_start": bool(getattr(env, "random_start", False)),
            "reset_noise_scale": float(getattr(env, "reset_noise_scale", 0.0)),
        },
        "ld_normalization": {
            "ld_objective": "single-point L/D at alpha=4 degrees",
            "design_alpha_index": int(env.design_alpha_index),
            "design_alpha": float(env.cruise_alphas[env.design_alpha_index])
            if 0 <= int(env.design_alpha_index) < len(env.cruise_alphas)
            else None,
            "ld_log_q05": float(env.ld_log_q05),
            "ld_log_q95": float(env.ld_log_q95),
            "ld_clip_max": float(env.ld_clip_max),
            "reward_low": float(env.reward_low),
            "reward_high": float(env.reward_high),
            "formal_quality": "ld_norm01 in [0, 1]",
        },
        "reward_weights": {
            "reward_mode": str(getattr(env, "reward_mode", "weighted-sum")),
            "alpha_ld": float(env.alpha_ld),
            "alpha_area": float(env.alpha_area),
            "design_score_quality_floor": float(env.design_score_quality_floor),
            "constraint_combination": str(env.constraint_combination),
            "cl_violation_penalty": float(env.cl_violation_penalty),
            "area_violation_penalty": float(env.area_violation_penalty),
            "q_area_constraint_floor": float(getattr(env, "q_area_constraint_floor", DEFAULT_Q_AREA_SELECTION_FLOOR)),
            "area_gate_scale": float(env.area_score_scale),
            "area_gate_min": float(env.area_gate_min),
            "area_reward_low": float(getattr(env, "area_reward_low", 0.0)),
            "area_reward_high": float(getattr(env, "area_reward_high", env.reward_high)),
            "area_reward_outside_max": float(getattr(env, "area_reward_outside_max", 0.0)),
            "area_reward_inside_gamma_legacy_unused": float(getattr(env, "area_reward_inside_gamma", 1.0)),
            "area_reward_objective_cap": (
                None if getattr(env, "area_reward_objective_cap", None) is None else float(env.area_reward_objective_cap)
            ),
            "area_quality": "inside target interval: max(0, 1 - ((area-target_area)/half_width)^2)",
            "area_preference": "track the requested interval midpoint; interval membership is enforced by an independent smooth gate",
            "design_score": (
                "if Cl feasible and q_area >= floor, optimize raw L/D; otherwise recover Cl/area feasibility"
                if str(getattr(env, "reward_mode", "weighted-sum")) == "constrained-ld"
                else (
                    "reward_high * (design_score_quality_floor + "
                    "(1-design_score_quality_floor) * scalarized_quality) - "
                    "cl_violation_penalty * normalized_cl_violation - "
                    "area_violation_penalty * normalized_area_violation"
                    if str(getattr(env, "constraint_combination", "multiplicative")) == "additive"
                    else (
                    "reward_high * gate_cl * gate_area * "
                    "(design_score_quality_floor + (1-design_score_quality_floor) * "
                    "[1 - max(w_ld*(1-q_ld), w_area*(1-q_area))/max(w_ld,w_area)])"
                    if str(getattr(env, "reward_mode", "weighted-sum")) == "tchebycheff"
                    else (
                        "reward_high * gate_cl * gate_area * "
                        "(design_score_quality_floor + "
                        "(1-design_score_quality_floor) * weighted_quality)"
                    )
                    )
                )
            ),
            "training_reward": "positive best-so-far design-score improvement plus terminal best-score bonus",
            "markov_state": "observation includes normalized best_design_score",
        },
        "episode": {
            "max_steps": int(env.max_steps),
            "early_stop_patience": int(env.early_stop_patience),
        },
        "constraints": {
            "cl_tolerance_rel": float(env.cl_tolerance_rel),
            "cl_gate_sharpness": float(env.gamma_cl),
            "cl_gate_power": float(env.cl_gate_power),
            "cl_gate_min": float(env.cl_gate_min),
            "cl_gate_formula": "gate_min + (1-gate_min)*exp(-sharpness*(max(0, abs(cl_error_rel)-tolerance)/tolerance)^cl_gate_power)",
            "normalized_cl_violation_formula": "max(0, abs(cl_error_rel)/cl_tolerance_rel - 1)",
            "area_gate_scale": float(env.area_score_scale),
            "area_gate_min": float(env.area_gate_min),
            "area_gate_formula": "gate_min + (1-gate_min)*exp(-(max(0, abs((area-target_area)/half_width)-1)/area_gate_scale)^2)",
            "normalized_area_violation_formula": "max(0, abs((area-target_area)/half_width) - 1)",
            "track_only_feasible_pareto": bool(env.track_only_feasible),
        },
        "condition_encoding": {
            "order": ["target_cl_scale", "ld_preference", "target_area_ratio"],
            "formulae": [
                "(target_cl / baseline_cl - 1.00) / 0.04",
                "(normalized_ld_weight - 0.50) / 0.40",
                "(target_area_ratio - 1.02) / 0.01",
            ],
            "training_grid_range": [-1.0, 1.0],
        },
        "condition_sampling": {
            "balanced_without_replacement": bool(getattr(env, "balanced_condition_sampling", False)),
        },
    }


def linear_learning_rate_schedule(
    initial_rate: float,
    final_rate: float,
) -> Callable[[float], float]:
    """Return an SB3 schedule from initial_rate to final_rate.

    Stable-Baselines3 supplies progress_remaining from 1.0 at the beginning
    to 0.0 at the end of ``learn``.
    """

    initial_rate = float(initial_rate)
    final_rate = float(final_rate)
    if initial_rate <= 0.0 or final_rate <= 0.0:
        raise ValueError("Learning rates must be positive.")

    def schedule(progress_remaining: float) -> float:
        progress = float(np.clip(progress_remaining, 0.0, 1.0))
        return float(final_rate + (initial_rate - final_rate) * progress)

    return schedule


def build_ppo_model(
    env,
    policy_kwargs: Dict,
    learning_rate: float | Callable[[float], float] = 1e-4,
    verbose: int = 1,
    n_steps: int = 2048,
    batch_size: int = 256,
    seed: Optional[int] = None,
    tensorboard_log: str = "results/tensorboard",
) -> PPO:
    return PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        n_steps=int(n_steps),
        batch_size=int(batch_size),
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        vf_coef=0.5,
        verbose=verbose,
        tensorboard_log=tensorboard_log,
        policy_kwargs=policy_kwargs,
        seed=seed,
    )


def build_training_policy(architecture, train_env, analysis_env, *, condition_residual=False, **ppo_kwargs):
    """Construct a fresh policy and apply the selected initialization exactly once."""
    if architecture not in POLICY_MODEL_NAMES:
        raise ValueError(f"Unknown policy architecture: {architecture}")
    if condition_residual and architecture != "film":
        raise ValueError("--condition-residual is only valid with --policy-architecture film")
    if architecture == "concat-matched":
        policy_kwargs = build_matched_concat_policy_kwargs()
    else:
        builder = build_beta_policy_kwargs if architecture == "beta-only" else build_film_policy_kwargs
        policy_kwargs = builder(analysis_env, condition_residual=condition_residual)
    model = build_ppo_model(train_env, policy_kwargs, **ppo_kwargs)
    if architecture == "neutral-film":
        initialize_neutral_film(model)
    return model, policy_kwargs


def summarize_design(
    env: MultiObjectiveAirfoilEnv,
    params: List[float],
    objectives: Dict,
    reward: float,
    reward_components: Dict,
    condition: Optional[Dict] = None,
) -> Dict:
    params_arr = np.asarray(params, dtype=float)
    n = env.n_weights
    delta = params_arr - np.asarray(env.baseline, dtype=float)
    condition = condition or asdict(env.current_condition)
    design = {
        "upper_weights": params_arr[:n].tolist(),
        "lower_weights": params_arr[n:].tolist(),
        "params": params_arr.tolist(),
        "reward": float(reward),
        "reward_unclipped": float(reward_components.get("reward_unclipped", reward)),
        "weighted_sum": float(reward_components.get("weighted_sum", 0.0)),
        "weighted_quality": float(reward_components.get("weighted_quality", 0.0)),
        "tchebycheff_quality": float(reward_components.get("tchebycheff_quality", 0.0)),
        "scalarized_quality": float(
            reward_components.get("scalarized_quality", reward_components.get("weighted_quality", 0.0))
        ),
        "ld_mean": float(objectives["ld_mean"]),
        "ld_normalized": float(objectives["ld_normalized"]),
        "ld_quality": float(objectives["ld_norm01"]),
        "ld_ratio_to_baseline": float(objectives["ld_ratio_to_baseline"]),
        "area": float(objectives["area"]),
        "area_target": float(objectives["area_target"]),
        "area_target_ratio": float(objectives["area_target_ratio"]),
        "area_half_width_ratio": float(objectives["area_half_width_ratio"]),
        "area_target_error_normalized": float(objectives["area_target_error_normalized"]),
        "area_position": float(objectives["area_position"]),
        "area_center_offset": float(objectives.get("area_center_offset", 0.0)),
        "area_distance_outside": float(objectives.get("area_distance_outside", 0.0)),
        "area_score_raw": float(objectives.get("area_score_raw", 0.0)),
        "area_quality": float(objectives.get("area_quality", 0.0)),
        "q_area": float(objectives["q_area"]),
        "area_error_rel": float(objectives["area_error_rel"]),
        "cl_cruise": float(objectives["cl_cruise"]),
        "cd_cruise": float(objectives["cd_cruise"]),
        "target_cl": float(objectives["target_cl"]),
        "cl_error_rel": float(objectives["cl_error_rel"]),
        "gate_cl": float(objectives["gate_cl"]),
        "gate_area": float(objectives["gate_area"]),
        "gate_total": float(objectives["gate_total"]),
        "is_feasible_gate": bool(objectives["is_feasible_gate"]),
        "is_area_feasible": bool(objectives["is_area_feasible"]),
        "is_engineering_feasible": bool(objectives["is_engineering_feasible"]),
        "area_min": float(objectives["area_min"]),
        "area_max": float(objectives["area_max"]),
        "ld_weight": float(objectives["ld_weight"]),
        "area_weight": float(objectives["area_weight"]),
        "l2_param_delta": float(np.linalg.norm(delta)),
        "max_abs_param_delta": float(np.max(np.abs(delta))),
        "condition": to_serializable(condition),
        "reward_components": to_serializable(reward_components),
    }
    design.update(constrained_ld_selection_components(design))
    return design


def evaluate_policy_once(
    model: PPO,
    env: MultiObjectiveAirfoilEnv,
    deterministic: bool = True,
    reset_options: Optional[Dict] = None,
    *,
    max_aero_calls: Optional[int] = None,
) -> Dict:
    """Run one trajectory. The optional single-angle call budget includes reset."""
    if max_aero_calls is not None:
        if type(max_aero_calls) is not int or max_aero_calls < 1:
            raise ValueError("max_aero_calls must allow at least the reset evaluation")
        if len(getattr(env, "cruise_alphas", (4.0,))) != 1:
            raise ValueError("A call-limited rollout requires a single design angle")
        initial_calls = env.aero_solver_call_count
    options = {"random_start": False}
    if reset_options:
        options.update(reset_options)
    obs, reset_info = env.reset(options=options)
    reset_aero = collect_aero_fields(reset_info.get("objectives", {}))
    done = False
    episode_reward = 0.0
    trajectory = []

    best_ld = -np.inf
    best_ld_params = None
    best_reward = -np.inf
    best_reward_design = None
    best_feasible_reward = -np.inf
    best_feasible_design = None
    best_selection_score = -np.inf
    best_selection_design = None

    while not done:
        if max_aero_calls is not None and env.aero_solver_call_count - initial_calls >= max_aero_calls:
            return dict(trajectory=trajectory, reset_aero=reset_aero, prefix_complete=False,
                        terminated=False, truncated=False, termination_reason="budget_boundary")
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        objectives = info["objectives"]
        reward_components = info["reward_components"]
        condition = info.get("condition", reset_info.get("condition", {}))
        design_reward = float(reward_components.get("design_score", reward_components.get("reward_unclipped", reward)))
        episode_reward += float(reward)

        traj_item = {
            "step": int(env.current_step),
            "params": env.params.copy().tolist(),
            "reward": float(design_reward),
            "training_reward": float(reward),
            "reward_unclipped": float(reward_components.get("reward_unclipped", design_reward)),
            "weighted_sum": float(reward_components.get("weighted_sum", 0.0)),
            "weighted_quality": float(reward_components.get("weighted_quality", 0.0)),
            "score_improvement": float(reward_components.get("score_improvement", 0.0)),
            "terminal_best_bonus": float(reward_components.get("terminal_best_bonus", 0.0)),
            "target_cl": float(objectives["target_cl"]),
            "ld_weight": float(objectives["ld_weight"]),
            "area_weight": float(objectives["area_weight"]),
            "design_alpha": float(objectives.get("design_alpha", 4.0)),
            "cl_cruise": float(objectives["cl_cruise"]),
            "cd_cruise": float(objectives["cd_cruise"]),
            "ld_mean": float(objectives["ld_mean"]),
            "ld_normalized": float(objectives["ld_normalized"]),
            "ld_quality": float(objectives["ld_norm01"]),
            "ld_ratio_to_baseline": float(objectives["ld_ratio_to_baseline"]),
            "area": float(objectives["area"]),
            "area_target": float(objectives["area_target"]),
            "area_target_ratio": float(objectives["area_target_ratio"]),
            "area_half_width_ratio": float(objectives["area_half_width_ratio"]),
            "area_target_error_normalized": float(objectives["area_target_error_normalized"]),
            "area_position": float(objectives["area_position"]),
            "area_center_offset": float(objectives.get("area_center_offset", 0.0)),
            "area_distance_outside": float(objectives.get("area_distance_outside", 0.0)),
            "area_score_raw": float(objectives.get("area_score_raw", 0.0)),
            "area_quality": float(objectives.get("area_quality", 0.0)),
            "q_area": float(objectives["q_area"]),
            "gate_area": float(objectives["gate_area"]),
            "gate_total": float(objectives["gate_total"]),
            "cl_error_rel": float(objectives["cl_error_rel"]),
            "is_feasible_gate": bool(objectives["is_feasible_gate"]),
            "is_area_feasible": bool(objectives["is_area_feasible"]),
            "is_engineering_feasible": bool(objectives["is_engineering_feasible"]),
            **collect_aero_fields(objectives),
            "condition": to_serializable(condition),
        }
        trajectory.append(traj_item)

        ld_value = float(objectives["ld_mean"])
        if ld_value > best_ld:
            best_ld = ld_value
            best_ld_params = env.params.copy().tolist()

        current_design = summarize_design(
            env,
            env.params.copy().tolist(),
            objectives,
            float(design_reward),
            reward_components,
            condition=condition,
        )
        if design_reward > best_reward:
            best_reward = float(design_reward)
            best_reward_design = current_design

        if current_design["is_engineering_feasible"] and design_reward > best_feasible_reward:
            best_feasible_reward = float(design_reward)
            best_feasible_design = current_design

        current_selection_score = _safe_float(current_design.get("selection_score"), default=-np.inf)
        if current_selection_score > best_selection_score:
            best_selection_score = float(current_selection_score)
            best_selection_design = current_design

    reported_best_design = best_selection_design or best_feasible_design or best_reward_design
    final_step_objectives = to_serializable(info["objectives"])
    final_output_design = reported_best_design
    if best_selection_design is not None:
        final_output_source = "best_selection_design"
    elif best_feasible_design is not None:
        final_output_source = "best_feasible_design"
    else:
        final_output_source = "best_reward_design"

    return {
        "condition": to_serializable(reset_info.get("condition", {})),
        "prefix_complete": True,
        "reset_aero": reset_aero,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "termination_reason": termination_reason(terminated, truncated),
        "deterministic": bool(deterministic),
        "episode_reward": float(episode_reward),
        "best_ld": float(best_ld),
        "best_ld_params": best_ld_params,
        "best_selection_design": to_serializable(best_selection_design),
        "best_selection_score": float(best_selection_score),
        "best_reward_design": to_serializable(best_reward_design),
        "best_feasible_design": to_serializable(best_feasible_design),
        "reported_best_design": to_serializable(reported_best_design),
        "final_output_source": final_output_source,
        "final_design": to_serializable(final_output_design),
        "final_objectives": to_serializable(final_output_design),
        "final_step_objectives": final_step_objectives,
        "trajectory": trajectory,
    }


def policy_result_selection_score(result: Dict, infeasible_penalty: float = 50.0) -> float:
    """Score one evaluated rollout for best-of-N policy inference."""
    return float(result_selection_score(result))


def evaluate_policy_best_of_n(
    model: PPO,
    env: MultiObjectiveAirfoilEnv,
    n_rollouts: int = 1,
    include_deterministic: bool = True,
    stochastic_random_start: bool = False,
    reset_options: Optional[Dict] = None,
) -> Dict:
    """Evaluate a policy using deterministic plus stochastic rollouts and keep the best design.

    The returned payload has the same top-level shape as evaluate_policy_once, with
    additional metadata and a compact list of all rollout candidates.
    """
    n_rollouts = max(1, int(n_rollouts))
    rollout_plan: list[tuple[bool, bool]] = []
    if include_deterministic:
        rollout_plan.append((True, False))
    while len(rollout_plan) < n_rollouts:
        rollout_plan.append((False, bool(stochastic_random_start)))

    results: list[Dict] = []
    for idx, (deterministic, random_start) in enumerate(rollout_plan, start=1):
        options = dict(reset_options or {})
        options["random_start"] = bool(random_start)
        result = evaluate_policy_once(
            model,
            env,
            deterministic=bool(deterministic),
            reset_options=options,
        )
        result["evaluation_rollout_index"] = int(idx)
        result["evaluation_deterministic"] = bool(deterministic)
        result["evaluation_random_start"] = bool(random_start)
        result["selection_score"] = policy_result_selection_score(result)
        result["selection_components"] = result_selection_components(result)
        results.append(result)

    best_index, best_result = max(
        enumerate(results),
        key=lambda item: (
            _safe_float(item[1].get("selection_score"), -np.inf),
            _safe_float(item[1].get("episode_reward"), -np.inf),
            _safe_float(item[1].get("best_ld"), -np.inf),
        ),
    )
    output = dict(best_result)
    selected_design, selected_source, selected_metrics = best_design_from_result(output)
    if selected_design:
        output["reported_best_design"] = to_serializable(selected_design)
        output["final_design"] = to_serializable(selected_design)
        output["final_objectives"] = to_serializable(selected_design)
        output["final_output_source"] = str(selected_source)
    output["selection_components"] = to_serializable(selected_metrics)
    output["evaluation_protocol"] = "best_of_n_policy_rollouts"
    output["evaluation_rollout_count"] = int(len(results))
    output["evaluation_best_rollout_index"] = int(best_index + 1)
    output["evaluation_include_deterministic"] = bool(include_deterministic)
    output["evaluation_stochastic_random_start"] = bool(stochastic_random_start)
    output["evaluation_rollouts"] = to_serializable(results)
    return to_serializable(output)


def evaluate_policy_on_condition_set(
    model: PPO,
    condition_list: Sequence[EpisodeCondition],
    repeats: int = 3,
    eval_rollouts: int = 1,
    include_deterministic: bool = True,
    stochastic_random_start: bool = False,
) -> List[Dict]:
    results = []
    for cond in progress_iter(condition_list, total=len(condition_list), desc="Condition evaluation"):
        env = make_env(condition_pool=[cond], sample_condition_on_reset=False, training=False)
        run_list = []
        for _ in progress_iter(range(repeats), total=repeats, desc=f"Repeats {cond.name}", leave=False):
            run_list.append(
                evaluate_policy_best_of_n(
                    model,
                    env,
                    n_rollouts=eval_rollouts,
                    include_deterministic=include_deterministic,
                    stochastic_random_start=stochastic_random_start,
                    reset_options={"condition": asdict(cond), "random_start": False},
                )
            )
        selected_designs = [r.get("reported_best_design") for r in run_list if r.get("reported_best_design")]
        feasible_rate = float(
            np.mean([1.0 if d.get("is_engineering_feasible", False) else 0.0 for d in selected_designs])
        ) if selected_designs else 0.0
        final_step_feasible_rate = float(
            np.mean(
                [
                    1.0
                    if r.get("final_step_objectives", {}).get("is_engineering_feasible", False)
                    else 0.0
                    for r in run_list
                ]
            )
        )
        results.append(
            {
                "condition": asdict(cond),
                "repeats": int(repeats),
                "mean_episode_reward": float(np.mean([r["episode_reward"] for r in run_list])),
                "mean_best_ld": float(np.mean([r["best_ld"] for r in run_list])),
                "mean_best_gate": float(np.mean([r["reported_best_design"]["gate_total"] for r in run_list if r.get("reported_best_design")])),
                "feasible_rate": feasible_rate,
                "final_step_feasible_rate": final_step_feasible_rate,
                "runs": run_list,
            }
        )
    return results


def build_meta_test_conditions(baseline_target_cl: float) -> List[EpisodeCondition]:
    """
    Conditions intentionally placed between or outside the training-grid values.
    They support a meta-learning-inspired evaluation protocol without changing
    the main conditional PPO + FiLM training algorithm.
    """
    specs = [
        (1.01, 0.75, 0.25, 0.982, 1.028, "interp_cl1.01_w0.75_a0.982_1.028"),
        (0.94, 0.65, 0.35, 0.990, 1.020, "interp_cl0.94_w0.65_a0.990_1.020"),
        (1.06, 0.55, 0.45, 0.992, 1.012, "shift_cl1.06_w0.55_a0.992_1.012"),
        (1.10, 0.45, 0.55, 0.988, 1.018, "extrap_cl1.10_w0.45_a0.988_1.018"),
    ]
    return [
        EpisodeCondition(
            target_cl=float(baseline_target_cl * cl_scale),
            ld_ratio=float(ld_ratio),
            area=float(area_ratio),
            area_min_ratio=float(area_min_ratio),
            area_max_ratio=float(area_max_ratio),
            name=name,
        )
        for cl_scale, ld_ratio, area_ratio, area_min_ratio, area_max_ratio, name in specs
    ]


def _evaluate_single_condition(
    model: PPO,
    condition: EpisodeCondition,
    eval_rollouts: int = 1,
    include_deterministic: bool = True,
    stochastic_random_start: bool = False,
    action_scale: float = 0.005,
    reset_noise_scale: float = 0.0,
) -> Dict:
    eval_env = make_env(
        condition_pool=[condition],
        sample_condition_on_reset=False,
        training=False,
        action_scale=action_scale,
        reset_noise_scale=reset_noise_scale,
    )
    return evaluate_policy_best_of_n(
        model,
        eval_env,
        n_rollouts=int(eval_rollouts),
        include_deterministic=bool(include_deterministic),
        stochastic_random_start=bool(stochastic_random_start),
        reset_options={"condition": asdict(condition), "random_start": False},
    )


def _checkpoint_safe_name(name: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(name))
    return safe.strip("_") or "condition"


def _clone_condition(condition: EpisodeCondition, *, target_cl: float, ld_ratio: float, name_suffix: str) -> EpisodeCondition:
    ld_ratio = float(np.clip(ld_ratio, 0.05, 0.95))
    return EpisodeCondition(
        target_cl=float(target_cl),
        ld_ratio=ld_ratio,
        area=float(1.0 - ld_ratio),
        area_min_ratio=float(condition.area_min_ratio),
        area_max_ratio=float(condition.area_max_ratio),
        name=f"{condition.name}_{name_suffix}",
    )


def build_few_shot_validation_conditions(condition: EpisodeCondition) -> List[EpisodeCondition]:
    """Small held-out neighborhood around the adaptation task for milestone selection."""
    return [
        _clone_condition(condition, target_cl=condition.target_cl * 0.995, ld_ratio=condition.ld_ratio, name_suffix="val_cl_low"),
        _clone_condition(condition, target_cl=condition.target_cl * 1.005, ld_ratio=condition.ld_ratio, name_suffix="val_cl_high"),
        _clone_condition(condition, target_cl=condition.target_cl, ld_ratio=condition.ld_ratio + 0.05, name_suffix="val_ld_high"),
        _clone_condition(condition, target_cl=condition.target_cl, ld_ratio=condition.ld_ratio - 0.05, name_suffix="val_area_high"),
    ]


def validation_score_from_result(result: Dict) -> float:
    return policy_result_selection_score(result)


def evaluate_few_shot_validation(
    model: PPO,
    validation_conditions: Sequence[EpisodeCondition],
    eval_rollouts: int = 1,
    include_deterministic: bool = True,
    stochastic_random_start: bool = False,
    action_scale: float = 0.005,
    reset_noise_scale: float = 0.0,
) -> Dict:
    results = [
        _evaluate_single_condition(
            model,
            cond,
            eval_rollouts=eval_rollouts,
            include_deterministic=include_deterministic,
            stochastic_random_start=stochastic_random_start,
            action_scale=action_scale,
            reset_noise_scale=reset_noise_scale,
        )
        for cond in validation_conditions
    ]
    scores = [validation_score_from_result(result) for result in results]
    finite_scores = [score for score in scores if np.isfinite(score)]
    return {
        "score": float(np.mean(finite_scores)) if finite_scores else float("-inf"),
        "scores": [float(score) for score in scores],
        "conditions": [asdict(cond) for cond in validation_conditions],
        "results": results,
    }


def _resolve_saved_model_path(model_path: str) -> str:
    if str(model_path).endswith(".zip"):
        return str(model_path)
    return str(model_path) + ".zip"


def configure_ppo_rollout_schedule(model: PPO, n_steps: int, batch_size: int) -> None:
    """Change PPO rollout/update granularity without rebuilding the policy."""
    n_steps = int(n_steps)
    batch_size = int(batch_size)
    if n_steps <= 1:
        raise ValueError("PPO n_steps must be greater than 1 when advantage normalization is enabled.")
    if batch_size <= 1:
        raise ValueError("PPO batch_size must be greater than 1.")
    if batch_size > n_steps * model.n_envs:
        raise ValueError(
            f"PPO batch_size={batch_size} cannot exceed n_steps * n_envs={n_steps * model.n_envs}."
        )

    rollout_buffer_class = model.rollout_buffer_class or model.rollout_buffer.__class__
    rollout_buffer_kwargs = getattr(model, "rollout_buffer_kwargs", {}) or {}
    model.n_steps = n_steps
    model.batch_size = batch_size
    model.rollout_buffer_class = rollout_buffer_class
    model.rollout_buffer_kwargs = rollout_buffer_kwargs
    model.rollout_buffer = rollout_buffer_class(
        model.n_steps,
        model.observation_space,
        model.action_space,
        device=model.device,
        gamma=model.gamma,
        gae_lambda=model.gae_lambda,
        n_envs=model.n_envs,
        **rollout_buffer_kwargs,
    )


FEW_SHOT_DEFAULT_ADAPTATION_STEPS = (250, 500, 1000, 2000, 5000)
FEW_SHOT_DEFAULT_N_STEPS = 250
FEW_SHOT_DEFAULT_BATCH_SIZE = 125
FEW_SHOT_DEFAULT_LEARNING_RATE = 1e-5
FEW_SHOT_DEFAULT_CLIP_RANGE = 0.05
FEW_SHOT_DEFAULT_EVAL_ROLLOUTS = 32
FEW_SHOT_DEFAULT_VALIDATION_ROLLOUTS = 4
FEW_SHOT_DEFAULT_TRAINABLE_MODE = "film-head"
FEW_SHOT_DEFAULT_REWARD_MODE = "weighted-sum"
FEW_SHOT_DEFAULT_Q_AREA_FLOOR = DEFAULT_Q_AREA_SELECTION_FLOOR
FEW_SHOT_DEFAULT_ACTION_SCALE = 0.005
FEW_SHOT_DEFAULT_RESET_NOISE_SCALE = 0.0
FEW_SHOT_DEFAULT_RESTARTS = 1


def run_few_shot_adaptation_benchmark(
    pretrained_model_path: str,
    pretrained_model: PPO,
    test_conditions: Sequence[EpisodeCondition],
    film_policy_kwargs: Dict,
    adaptation_steps: Sequence[int] = FEW_SHOT_DEFAULT_ADAPTATION_STEPS,
    scratch_steps: int = 5000,
    checkpoint_dir: Optional[str] = "models/few_shot_best",
    include_from_scratch: bool = True,
    few_shot_learning_rate: Optional[float] = FEW_SHOT_DEFAULT_LEARNING_RATE,
    few_shot_clip_range: Optional[float] = FEW_SHOT_DEFAULT_CLIP_RANGE,
    few_shot_n_steps: int = FEW_SHOT_DEFAULT_N_STEPS,
    few_shot_batch_size: int = FEW_SHOT_DEFAULT_BATCH_SIZE,
    few_shot_eval_rollouts: int = FEW_SHOT_DEFAULT_EVAL_ROLLOUTS,
    few_shot_validation_rollouts: int = FEW_SHOT_DEFAULT_VALIDATION_ROLLOUTS,
    few_shot_eval_random_start: bool = False,
    few_shot_area_reward_cap: Optional[float] = 49.0,
    few_shot_trainable_mode: str = FEW_SHOT_DEFAULT_TRAINABLE_MODE,
    few_shot_reward_mode: str = FEW_SHOT_DEFAULT_REWARD_MODE,
    few_shot_q_area_floor: float = FEW_SHOT_DEFAULT_Q_AREA_FLOOR,
    few_shot_action_scale: float = FEW_SHOT_DEFAULT_ACTION_SCALE,
    few_shot_random_start: bool = False,
    few_shot_reset_noise_scale: float = FEW_SHOT_DEFAULT_RESET_NOISE_SCALE,
    few_shot_eval_reset_noise_scale: Optional[float] = None,
    few_shot_restarts: int = FEW_SHOT_DEFAULT_RESTARTS,
    few_shot_restart_seed: Optional[int] = None,
) -> Dict:
    """
    Evaluate unseen design-requirement tasks with three protocols:
      1. zero-shot: no parameter update
      2. few-shot: freeze the shared backbone and continue adapting
         FiLM/output layers at cumulative milestone budgets
      3. from-scratch: train a fresh conditional PPO with the same step budget

    The selected checkpoint is chosen from zero-shot and all reached few-shot
    milestones using a held-out validation neighborhood. Few-shot PPO uses its
    own rollout length so budgets such as 500/1000/2000/5000 correspond to the
    requested environment-step counts rather than the main-training n_steps.
    Completed training episodes are logged separately from milestone
    evaluations so learning curves can be plotted without mixing the two.
    """
    task_results = []
    adaptation_milestones = sorted({int(step) for step in adaptation_steps if int(step) > 0})
    previous_step = 0
    misaligned = []
    for milestone in adaptation_milestones:
        increment = int(milestone - previous_step)
        if increment <= 0 or increment % int(few_shot_n_steps) != 0:
            misaligned.append((milestone, increment))
        previous_step = milestone
    if misaligned:
        raise ValueError(
            "Few-shot adaptation milestones must advance in exact multiples of "
            f"few_shot_n_steps={int(few_shot_n_steps)} to avoid PPO overshooting. "
            f"Misaligned milestones: {misaligned}"
        )
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    restart_count = max(1, int(few_shot_restarts))
    eval_reset_noise_scale = (
        float(few_shot_reset_noise_scale)
        if few_shot_eval_reset_noise_scale is None
        else float(few_shot_eval_reset_noise_scale)
    )

    for condition in progress_iter(test_conditions, total=len(test_conditions), desc="Few-shot tasks"):
        zero_shot = _evaluate_single_condition(
            pretrained_model,
            condition,
            eval_rollouts=few_shot_eval_rollouts,
            stochastic_random_start=few_shot_eval_random_start,
            action_scale=few_shot_action_scale,
            reset_noise_scale=eval_reset_noise_scale,
        )
        validation_conditions = build_few_shot_validation_conditions(condition)
        zero_shot_validation = evaluate_few_shot_validation(
            pretrained_model,
            validation_conditions,
            eval_rollouts=few_shot_validation_rollouts,
            stochastic_random_start=few_shot_eval_random_start,
            action_scale=few_shot_action_scale,
            reset_noise_scale=eval_reset_noise_scale,
        )
        zero_shot_target_score = policy_result_selection_score(zero_shot)
        zero_shot_candidate = {
            "protocol": "zero_shot",
            "adaptation_steps": 0,
            "increment_steps": 0,
            "result": zero_shot,
            "target_selection_score": float(zero_shot_target_score),
            "validation_score": float(zero_shot_validation["score"]),
            "validation": zero_shot_validation,
            "is_validation_best": False,
            "is_selected_checkpoint": True,
            "is_target_best_checkpoint": True,
            "is_target_best_few_shot": False,
            "checkpoint_path": _resolve_saved_model_path(pretrained_model_path),
            "target_best_checkpoint_path": _resolve_saved_model_path(pretrained_model_path),
            "episode_history": [],
            "episode_count": 0,
        }

        few_shot_runs = []
        few_shot_episode_history_all = []
        freeze_info = {"trainable": [], "frozen": []}
        best_few_shot_validation_score = -np.inf
        selected_validation_score = float(zero_shot_validation["score"])
        best_few_shot_run = None
        best_few_shot_checkpoint_path = None
        best_target_few_shot_score = -np.inf
        target_best_few_shot_run = None
        target_best_few_shot_checkpoint_path = None
        selected_checkpoint = zero_shot_candidate
        selected_checkpoint_path = zero_shot_candidate["checkpoint_path"]

        for restart_index in progress_iter(
            range(restart_count),
            total=restart_count,
            desc=f"Restarts {condition.name}",
            leave=False,
        ):
            restart_seed = None if few_shot_restart_seed is None else int(few_shot_restart_seed) + int(restart_index)
            if restart_seed is not None:
                np.random.seed(restart_seed)
                torch.manual_seed(restart_seed)

            adapt_env = DummyVecEnv([
                lambda cond=condition: Monitor(
                    RecordEpisodeStatistics(
                        make_env(
                            condition_pool=[cond],
                            sample_condition_on_reset=False,
                            training=False,
                            area_reward_objective_cap=few_shot_area_reward_cap,
                            reward_mode=few_shot_reward_mode,
                            q_area_constraint_floor=few_shot_q_area_floor,
                            action_scale=few_shot_action_scale,
                            random_start=few_shot_random_start,
                            reset_noise_scale=few_shot_reset_noise_scale,
                        )
                    )
                )
            ])
            if restart_seed is not None:
                try:
                    adapt_env.seed(restart_seed)
                except Exception:
                    pass

            adapted_model = load_ppo_checkpoint(pretrained_model_path, env=adapt_env)
            if restart_seed is not None:
                try:
                    adapted_model.set_random_seed(restart_seed)
                except Exception:
                    pass
            configure_ppo_rollout_schedule(adapted_model, few_shot_n_steps, few_shot_batch_size)
            freeze_info = configure_transfer_learning_trainable_params(
                adapted_model,
                learning_rate=few_shot_learning_rate,
                trainable_mode=few_shot_trainable_mode,
            )
            if few_shot_clip_range is not None:
                clip_value = float(few_shot_clip_range)
                adapted_model.clip_range = lambda _: clip_value
            trained_steps = 0
            adaptation_history = EpisodeRewardHistoryCallback("few_shot")
            restart_suffix = "" if restart_count == 1 else f"_restart{int(restart_index) + 1:02d}"

            for steps in progress_iter(
                adaptation_milestones,
                total=len(adaptation_milestones),
                desc=f"Adapt {condition.name}{restart_suffix}",
                leave=False,
            ):
                train_from_steps = int(trained_steps)
                train_to_steps = int(steps)
                increment_steps = int(train_to_steps - train_from_steps)
                history_start = len(adaptation_history.episode_history)
                if increment_steps > 0:
                    message = (
                        f"[few-shot] {condition.name}{restart_suffix}: train "
                        f"{train_from_steps}->{train_to_steps} steps "
                        f"(increment {increment_steps})"
                    )
                    if tqdm is not None:
                        tqdm.write(message)
                    else:
                        print(message)
                    adapted_model.learn(
                        total_timesteps=increment_steps,
                        progress_bar=False,
                        reset_num_timesteps=False,
                        callback=adaptation_history,
                    )
                    trained_steps = train_to_steps
                result = _evaluate_single_condition(
                    adapted_model,
                    condition,
                    eval_rollouts=few_shot_eval_rollouts,
                    stochastic_random_start=few_shot_eval_random_start,
                    action_scale=few_shot_action_scale,
                    reset_noise_scale=eval_reset_noise_scale,
                )
                validation = evaluate_few_shot_validation(
                    adapted_model,
                    validation_conditions,
                    eval_rollouts=few_shot_validation_rollouts,
                    stochastic_random_start=few_shot_eval_random_start,
                    action_scale=few_shot_action_scale,
                    reset_noise_scale=eval_reset_noise_scale,
                )
                increment_history = [
                    {
                        **row,
                        "restart_index": int(restart_index),
                        "restart_seed": restart_seed,
                    }
                    for row in adaptation_history.history_since(history_start)
                ]
                few_shot_episode_history_all.extend(increment_history)
                increment_summary = adaptation_history.summary(history_start)
                cumulative_summary = adaptation_history.summary()
                run_item = {
                    "protocol": "few_shot",
                    "restart_index": int(restart_index),
                    "restart_seed": restart_seed,
                    "adaptation_steps": train_to_steps,
                    "train_from_steps": train_from_steps,
                    "train_to_steps": train_to_steps,
                    "increment_steps": int(max(increment_steps, 0)),
                    "learn_total_timesteps": int(max(increment_steps, 0)),
                    "result": result,
                    "target_selection_score": float(policy_result_selection_score(result)),
                    "validation_score": float(validation["score"]),
                    "validation": validation,
                    "episode_history": increment_history,
                    "episode_history_scope": "increment_since_previous_milestone",
                    "increment_episode_history": increment_history,
                    "episode_count": cumulative_summary["episode_count"],
                    "cumulative_episode_count": cumulative_summary["episode_count"],
                    "mean_episode_reward": cumulative_summary["mean_episode_reward"],
                    "last_episode_reward": cumulative_summary["last_episode_reward"],
                    "best_episode_reward": cumulative_summary["best_episode_reward"],
                    "increment_episode_count": increment_summary["episode_count"],
                    "increment_mean_episode_reward": increment_summary["mean_episode_reward"],
                    "increment_last_episode_reward": increment_summary["last_episode_reward"],
                    "increment_best_episode_reward": increment_summary["best_episode_reward"],
                    "is_validation_best": False,
                    "is_selected_checkpoint": False,
                    "is_target_best_checkpoint": False,
                    "is_target_best_few_shot": False,
                    "checkpoint_path": None,
                    "target_best_checkpoint_path": None,
                }
                if run_item["target_selection_score"] > best_target_few_shot_score:
                    best_target_few_shot_score = float(run_item["target_selection_score"])
                    target_best_few_shot_run = run_item
                    if checkpoint_dir:
                        checkpoint_base = os.path.join(
                            checkpoint_dir,
                            f"{_checkpoint_safe_name(condition.name)}{restart_suffix}_target_best",
                        )
                        adapted_model.save(checkpoint_base)
                        target_best_few_shot_checkpoint_path = checkpoint_base + ".zip"
                        run_item["target_best_checkpoint_path"] = target_best_few_shot_checkpoint_path

                if validation["score"] > best_few_shot_validation_score:
                    best_few_shot_validation_score = float(validation["score"])
                    run_item["is_validation_best"] = True
                    best_few_shot_run = run_item
                    if checkpoint_dir:
                        checkpoint_base = os.path.join(
                            checkpoint_dir,
                            f"{_checkpoint_safe_name(condition.name)}{restart_suffix}_few_shot_best",
                        )
                        adapted_model.save(checkpoint_base)
                        best_few_shot_checkpoint_path = checkpoint_base + ".zip"
                        run_item["checkpoint_path"] = best_few_shot_checkpoint_path

                if validation["score"] > selected_validation_score:
                    selected_validation_score = float(validation["score"])
                    selected_checkpoint = run_item
                    if checkpoint_dir:
                        checkpoint_base = os.path.join(
                            checkpoint_dir,
                            f"{_checkpoint_safe_name(condition.name)}{restart_suffix}_selected",
                        )
                        adapted_model.save(checkpoint_base)
                        selected_checkpoint_path = checkpoint_base + ".zip"
                        run_item["checkpoint_path"] = selected_checkpoint_path
                few_shot_runs.append(run_item)

        zero_shot_candidate["is_selected_checkpoint"] = selected_checkpoint is zero_shot_candidate
        target_best_checkpoint = zero_shot_candidate
        target_best_checkpoint_path = zero_shot_candidate["target_best_checkpoint_path"]
        if target_best_few_shot_run is not None and best_target_few_shot_score > zero_shot_target_score:
            target_best_checkpoint = target_best_few_shot_run
            target_best_checkpoint_path = target_best_few_shot_checkpoint_path or target_best_few_shot_run.get("checkpoint_path")
        if best_few_shot_run is not None:
            for run_item in few_shot_runs:
                run_item["is_validation_best"] = run_item is best_few_shot_run
                run_item["is_selected_checkpoint"] = run_item is selected_checkpoint
                run_item["is_target_best_checkpoint"] = run_item is target_best_checkpoint
                run_item["is_target_best_few_shot"] = run_item is target_best_few_shot_run
        zero_shot_candidate["is_target_best_checkpoint"] = target_best_checkpoint is zero_shot_candidate

        scratch_payload = {
            "training_steps": int(scratch_steps),
            "result": None,
            "skipped": True,
            "episode_history": [],
            "episode_count": 0,
        }
        if include_from_scratch and int(scratch_steps) > 0:
            scratch_env = DummyVecEnv([
                lambda cond=condition: Monitor(
                    RecordEpisodeStatistics(
                        make_env(condition_pool=[cond], sample_condition_on_reset=False, training=True)
                    )
                )
            ])
            scratch_model = build_ppo_model(
                scratch_env,
                film_policy_kwargs,
                learning_rate=1e-4,
                verbose=0,
                n_steps=few_shot_n_steps,
                batch_size=few_shot_batch_size,
            )
            scratch_history = EpisodeRewardHistoryCallback("from_scratch")
            scratch_model.learn(
                total_timesteps=int(scratch_steps),
                progress_bar=tqdm is not None,
                callback=scratch_history,
            )
            scratch_summary = scratch_history.summary()
            scratch_payload = {
                "training_steps": int(scratch_steps),
                "result": _evaluate_single_condition(
                    scratch_model,
                    condition,
                    eval_rollouts=few_shot_eval_rollouts,
                    stochastic_random_start=few_shot_eval_random_start,
                ),
                "skipped": False,
                "episode_history": scratch_history.history_snapshot(),
                "episode_count": scratch_summary["episode_count"],
                "mean_episode_reward": scratch_summary["mean_episode_reward"],
                "last_episode_reward": scratch_summary["last_episode_reward"],
                "best_episode_reward": scratch_summary["best_episode_reward"],
            }

        task_results.append(
            {
                "condition": asdict(condition),
                "zero_shot": zero_shot,
                "zero_shot_candidate": zero_shot_candidate,
                "zero_shot_validation_score": float(zero_shot_validation["score"]),
                "zero_shot_validation": zero_shot_validation,
                "few_shot": few_shot_runs,
                "best_few_shot": best_few_shot_run,
                "best_few_shot_steps": int(best_few_shot_run["adaptation_steps"]) if best_few_shot_run else None,
                "best_few_shot_validation_score": (
                    float(best_few_shot_validation_score) if np.isfinite(best_few_shot_validation_score) else None
                ),
                "best_few_shot_checkpoint": best_few_shot_checkpoint_path,
                "target_best_few_shot": target_best_few_shot_run,
                "target_best_few_shot_steps": int(target_best_few_shot_run["adaptation_steps"]) if target_best_few_shot_run else None,
                "target_best_few_shot_score": (
                    float(best_target_few_shot_score) if np.isfinite(best_target_few_shot_score) else None
                ),
                "target_best_few_shot_checkpoint": target_best_few_shot_checkpoint_path,
                "target_best_checkpoint": target_best_checkpoint,
                "target_best_checkpoint_protocol": target_best_checkpoint.get("protocol", "zero_shot"),
                "target_best_checkpoint_steps": int(target_best_checkpoint.get("adaptation_steps", 0)),
                "target_best_checkpoint_score": float(policy_result_selection_score(target_best_checkpoint.get("result", {}))),
                "target_best_checkpoint_path": target_best_checkpoint_path,
                "selected_checkpoint": selected_checkpoint,
                "selected_checkpoint_protocol": selected_checkpoint.get("protocol", "few_shot"),
                "selected_checkpoint_steps": int(selected_checkpoint.get("adaptation_steps", 0)),
                "selected_checkpoint_validation_score": float(selected_validation_score),
                "selected_checkpoint_path": selected_checkpoint_path,
                "few_shot_validation_conditions": [asdict(cond) for cond in validation_conditions],
                "few_shot_episode_history": few_shot_episode_history_all,
                "few_shot_episode_count": int(len(few_shot_episode_history_all)),
                "from_scratch": scratch_payload,
                "adapted_parameter_names": freeze_info["trainable"] if freeze_info else [],
                "frozen_parameter_count": len(freeze_info["frozen"]) if freeze_info else 0,
            }
        )

    return {
        "protocol": "meta_learning_inspired_few_shot_adaptation",
        "adaptation_protocol": "cumulative_continuation_with_zero_shot_candidate_and_validation_selected_checkpoint",
        "pretrained_model_path": pretrained_model_path,
        "adaptation_steps": adaptation_milestones,
        "scratch_steps": int(scratch_steps),
        "include_from_scratch": bool(include_from_scratch),
        "checkpoint_dir": checkpoint_dir,
        "few_shot_learning_rate": float(few_shot_learning_rate) if few_shot_learning_rate is not None else None,
        "few_shot_clip_range": float(few_shot_clip_range) if few_shot_clip_range is not None else None,
        "few_shot_n_steps": int(few_shot_n_steps),
        "few_shot_batch_size": int(few_shot_batch_size),
        "few_shot_eval_rollouts": int(few_shot_eval_rollouts),
        "few_shot_validation_rollouts": int(few_shot_validation_rollouts),
        "few_shot_eval_random_start": bool(few_shot_eval_random_start),
        "few_shot_area_reward_cap": None if few_shot_area_reward_cap is None else float(few_shot_area_reward_cap),
        "few_shot_trainable_mode": str(few_shot_trainable_mode),
        "few_shot_reward_mode": str(few_shot_reward_mode),
        "few_shot_q_area_floor": float(few_shot_q_area_floor),
        "few_shot_action_scale": float(few_shot_action_scale),
        "few_shot_random_start": bool(few_shot_random_start),
        "few_shot_reset_noise_scale": float(few_shot_reset_noise_scale),
        "few_shot_eval_reset_noise_scale": float(eval_reset_noise_scale),
        "few_shot_restarts": int(restart_count),
        "few_shot_restart_seed": None if few_shot_restart_seed is None else int(few_shot_restart_seed),
        "evaluation_protocol": "deterministic_plus_stochastic_best_of_n_by_feasible_area_ld",
        "selection_protocol": "zero_shot_and_few_shot_checkpoints_selected_by_best_of_n_validation_score",
        "target_best_protocol": "zero_shot_and_few_shot_checkpoints_rescored_on_target_condition_by_feasible_area_ld",
        "tasks": task_results,
    }


def configure_transfer_learning_trainable_params(
    model: PPO,
    learning_rate: Optional[float] = None,
    trainable_mode: str = FEW_SHOT_DEFAULT_TRAINABLE_MODE,
) -> Dict[str, object]:
    """
    Freeze policy parameters for few-shot adaptation.

    Modes:
      - film-only: FiLM layers only.
      - film-head: FiLM layers, final policy/value heads, and log_std.
      - policy-tail: film-head plus the last hidden policy layer.
      - policy-all: film-head plus all policy hidden layers.

    Based on conditional_policy.py, the FiLM-specific modules are named:
      - features_extractor.film_1
      - features_extractor.film_2
    """
    mode = str(trainable_mode or FEW_SHOT_DEFAULT_TRAINABLE_MODE).strip().lower().replace("_", "-")
    valid_modes = {"film-only", "film-head", "policy-tail", "policy-all"}
    if mode not in valid_modes:
        raise ValueError(f"Unknown few-shot trainable mode '{trainable_mode}'. Valid modes: {sorted(valid_modes)}")

    trainable_names: List[str] = []
    frozen_names: List[str] = []
    trainable_substrings = [
        "features_extractor.film_1",
        "features_extractor.film_2",
    ]
    if mode in {"film-head", "policy-tail", "policy-all"}:
        trainable_substrings.extend(
            [
                "action_net",
                "value_net",
                "log_std",
            ]
        )
    if mode == "policy-tail":
        trainable_substrings.extend(
            [
                "mlp_extractor.policy_net.2",
                "mlp_extractor.policy_net.3",
            ]
        )
    elif mode == "policy-all":
        trainable_substrings.append("mlp_extractor.policy_net")

    for name, param in model.policy.named_parameters():
        keep_trainable = any(key in name for key in trainable_substrings)
        param.requires_grad = keep_trainable
        if keep_trainable:
            trainable_names.append(name)
        else:
            frozen_names.append(name)

    if not trainable_names:
        raise RuntimeError(
            f"No trainable parameters matched the few-shot trainable mode '{mode}'. "
            "Please inspect model.policy.named_parameters() and update the filter names."
        )

    lr = float(learning_rate) if learning_rate is not None else float(model.lr_schedule(1.0))
    model.learning_rate = lr
    model.lr_schedule = lambda _: lr

    optimizer_kwargs = getattr(model.policy, "optimizer_kwargs", {})
    model.policy.optimizer = model.policy.optimizer_class(
        [p for p in model.policy.parameters() if p.requires_grad],
        lr=lr,
        **optimizer_kwargs,
    )
    return {"mode": mode, "trainable": trainable_names, "frozen": frozen_names}


def plot_single_history_publication(
    values: List[float],
    xlabel: str,
    ylabel: str,
    title: str,
    moving_average_window: Optional[int] = None,
    baseline_value: Optional[float] = None,
    baseline_label: Optional[str] = None,
    show_raw_label: bool = False,
):
    configure_publication_plots("aiaa")

    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    x = np.arange(1, len(values) + 1)

    raw_color = "#A7B3FF"
    avg_color = "#0B57E3"

    raw_label = "Raw Reward" if show_raw_label else None
    ax.plot(x, values, color=raw_color, linewidth=1.0, alpha=0.85, label=raw_label, zorder=1)

    if moving_average_window is not None and len(values) >= moving_average_window:
        kernel = np.ones(moving_average_window, dtype=float) / moving_average_window
        smooth = np.convolve(np.asarray(values, dtype=float), kernel, mode="valid")
        x_smooth = np.arange(moving_average_window, len(values) + 1)
        avg_label = f"Moving Avg ({moving_average_window})" if show_raw_label else ylabel
        ax.plot(x_smooth, smooth, color=avg_color, linewidth=2.0, label=avg_label, zorder=2)

    if baseline_value is not None:
        ax.axhline(y=baseline_value, color="k", linestyle="--", linewidth=1.0, label=baseline_label or "Baseline")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if show_raw_label or baseline_value is not None:
        ax.legend()
    plt.tight_layout()
    return fig


def _safe_float(value, default: float = float("nan")) -> float:
    try:
        out = float(value)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _ema(values: Sequence[float], alpha: float = 0.30) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, arr.size):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _rolling_median(values: Sequence[float], window: int = 3) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    window = max(1, min(int(window), arr.size))
    half = window // 2
    smooth = np.empty_like(arr)
    for i in range(arr.size):
        lo = max(0, i - half)
        hi = min(arr.size, i + half + 1)
        smooth[i] = float(np.median(arr[lo:hi]))
    return smooth


def get_design_score_at_reset(env: MultiObjectiveAirfoilEnv, condition: Optional[EpisodeCondition | Dict] = None) -> float:
    options = {"random_start": False}
    if condition is not None:
        options["condition"] = asdict(condition) if isinstance(condition, EpisodeCondition) else condition
    _, info = env.reset(options=options)
    components = info.get("reward_components", {})
    return _safe_float(components.get("design_score", info.get("design_score")), default=0.0)


def plot_eval_diagnostic_publication(
    eval_history: Sequence[Dict],
    baseline_design_score: Optional[float] = None,
    title: str = "Fixed-Condition Policy Evaluation",
    smoothing_alpha: float = 0.30,
):
    configure_publication_plots("aiaa")

    rows = []
    for idx, item in enumerate(eval_history):
        best = (
            item.get("reported_best_design")
            or item.get("best_design")
            or item.get("best_feasible_design")
            or item.get("best_reward_design")
            or {}
        )
        design_score = _safe_float(best.get("reward", best.get("reward_unclipped")))
        if not np.isfinite(design_score):
            continue
        timestep = _safe_float(item.get("timesteps"), default=float(idx + 1))
        initial = _safe_float(
            best.get("reward_components", {}).get("initial_design_score"),
            default=baseline_design_score if baseline_design_score is not None else design_score,
        )
        rows.append(
            {
                "timestep": timestep,
                "design_score": design_score,
                "score_gain": design_score - initial,
                "ld_mean": _safe_float(best.get("ld_mean")),
                "q_area": _safe_float(best.get("q_area")),
                "cl_error_abs": abs(_safe_float(best.get("cl_error_rel"))),
            }
        )

    if not rows:
        fig, ax = plt.subplots(figsize=(6.5, 3.0))
        ax.set_title(title)
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Score Gain")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig

    x = np.asarray([row["timestep"] for row in rows], dtype=float)
    gain = np.asarray([row["score_gain"] for row in rows], dtype=float)
    score = np.asarray([row["design_score"] for row in rows], dtype=float)
    ema_gain = _ema(gain, alpha=smoothing_alpha)
    median_gain = _rolling_median(gain, window=3 if len(gain) < 10 else 5)

    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.axhline(0.0, color="0.25", linestyle="--", linewidth=1.0, label="Baseline")
    ax.plot(x, gain, "o", color="#8EA0FF", markersize=3.5, alpha=0.75, label="Eval Score Gain")
    ax.plot(x, ema_gain, color="#0B57E3", linewidth=2.0, label=f"EMA ({smoothing_alpha:.2f})")
    if len(gain) >= 3:
        ax.plot(x, median_gain, color="#138A36", linewidth=1.6, linestyle="-.", label="Rolling Median")

    ax2 = ax.twinx()
    ax2.plot(x, score, color="#D97706", linewidth=1.2, alpha=0.65, label="Design Score")
    ax2.set_ylabel(r"Design Score $J$")

    ax.set_xlabel("Timestep")
    ax.set_ylabel(r"Score Gain $\Delta J$")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, loc="best")
    plt.tight_layout()
    return fig


def cst_weights_to_airfoil_closed_coords(upper_weights: List[float], lower_weights: List[float], n_points: int = 121):
    upper_weights = np.asarray(upper_weights, dtype=float)
    lower_weights = np.asarray(lower_weights, dtype=float)
    n = len(upper_weights) - 1
    beta = np.linspace(0.0, np.pi, n_points)
    x = 0.5 * (1.0 - np.cos(beta))
    class_fn = np.sqrt(np.clip(x, 0.0, 1.0)) * (1.0 - np.clip(x, 0.0, 1.0))
    basis = []
    for i in range(n + 1):
        coeff = math.comb(n, i)
        basis.append(coeff * (x ** i) * ((1.0 - x) ** (n - i)))
    B = np.asarray(basis)
    yu = class_fn * np.dot(upper_weights, B)
    yl = class_fn * np.dot(lower_weights, B)

    coords = np.column_stack([
        np.concatenate([x[::-1], x[1:]]),
        np.concatenate([yu[::-1], yl[1:]]),
    ])
    return coords


def plot_airfoil_geometry_comparison(baseline_coords: np.ndarray, optimized_coords: np.ndarray):
    configure_publication_plots("aiaa")
    fig, ax = plt.subplots(figsize=(6.5, 3.0))

    ax.fill(baseline_coords[:, 0], baseline_coords[:, 1], color="#A7B3FF", alpha=0.35, label="Baseline CST-fit NACA 2412")
    ax.plot(baseline_coords[:, 0], baseline_coords[:, 1], color="#5E6AD2", linewidth=1.5)
    ax.fill(optimized_coords[:, 0], optimized_coords[:, 1], color="#7BC67B", alpha=0.25, label="RL-Optimized CST")
    ax.plot(optimized_coords[:, 0], optimized_coords[:, 1], color="#138A36", linewidth=1.8)

    ax.set_xlabel("x/c")
    ax.set_ylabel("y/c")
    ax.set_title("Airfoil Geometry Comparison")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    return fig


def plot_pareto_ld_q_area(pareto_points: List[Dict], baseline_point: Dict):
    configure_publication_plots("aiaa")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    grouped: Dict[Tuple, List[Dict]] = {}
    for point in pareto_points:
        condition = point.get("condition", {}) or {}
        key = (
            float(point.get("target_cl", condition.get("target_cl", 0.0))),
            float(point.get("ld_weight", condition.get("ld_ratio", 0.0))),
            float(point.get("area_weight", condition.get("area", 0.0))),
            float(point.get("area_min_ratio", condition.get("area_min_ratio", 0.0))),
            float(point.get("area_max_ratio", condition.get("area_max_ratio", 0.0))),
        )
        grouped.setdefault(key, []).append(point)

    cmap = plt.get_cmap("tab10", max(len(grouped), 1))
    for idx, (key, points) in enumerate(sorted(grouped.items())):
        points_sorted = sorted(points, key=lambda p: float(p["ld_mean"]))
        x = np.array([float(p["ld_mean"]) for p in points_sorted], dtype=float)
        y = np.array([float(p["q_area"]) for p in points_sorted], dtype=float)
        color = cmap(idx)
        label = (
            rf"$C_l$={key[0]:.3f}, "
            rf"$w_{{L/D}}$={key[1]:.2f}, "
            rf"$w_A$={key[2]:.2f}"
        )
        ax.scatter(x, y, s=28, alpha=0.88, color=color, label=label)
        if len(x) >= 2:
            ax.plot(x, y, color=color, linewidth=1.0, alpha=0.65)

    ax.scatter(
        [float(baseline_point["ld_mean"])],
        [float(baseline_point["q_area"])],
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
    ax.set_title(r"Conditioned Pareto Fronts: $L/D$ vs $q_{area}$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    plt.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description="Train the revised conditional FiLM-PPO airfoil policy.")
    parser.add_argument("--total-timesteps", type=int, default=300000)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-name", default=None, help="Defaults to seed_<seed>.")
    parser.add_argument("--results-root", default="results/reviewer_revision")
    parser.add_argument("--models-root", default="models/reviewer_revision")
    parser.add_argument("--eval-freq", type=int, default=25000)
    parser.add_argument("--checkpoint-freq", type=int, default=25000)
    parser.add_argument(
        "--design-score-quality-floor",
        type=float,
        default=0.50,
        help="Feasibility-oriented floor in gate*(floor+(1-floor)*scalarized_quality).",
    )
    parser.add_argument(
        "--reward-mode",
        choices=["weighted-sum", "tchebycheff"],
        default="weighted-sum",
        help="Bounded multi-objective scalarization used by the design score.",
    )
    parser.add_argument(
        "--cl-gate-power",
        type=float,
        default=2.0,
        help=(
            "Power applied to the tolerance-normalized CL violation. "
            "Use 2.0 for the legacy quadratic gate and 1.0 for the v6A "
            "boundary-sensitive linear-exponential gate."
        ),
    )
    parser.add_argument(
        "--condition-residual",
        action="store_true",
        help=(
            "Add a zero-initialized direct residual from the encoded condition "
            "to the final FiLM features. Disabled by default for checkpoint compatibility."
        ),
    )
    parser.add_argument(
        "--constraint-combination",
        choices=["multiplicative", "additive"],
        default="multiplicative",
        help="Combine feasibility and preference by the legacy gate product or v7 additive penalties.",
    )
    parser.add_argument(
        "--cl-violation-penalty",
        type=float,
        default=25.0,
        help="Score penalty per tolerance-normalized CL violation in additive mode.",
    )
    parser.add_argument(
        "--area-violation-penalty",
        type=float,
        default=25.0,
        help="Score penalty per normalized half-width outside the area interval in additive mode.",
    )
    parser.add_argument("--learning-rate-start", type=float, default=1e-4)
    parser.add_argument("--learning-rate-end", type=float, default=1e-4)
    parser.add_argument(
        "--policy-architecture",
        choices=list(POLICY_MODEL_NAMES),
        default="film",
        help=(
            "Choose standard FiLM, FiLM with unit initial scales (neutral-film), "
            "additive conditioning (beta-only), or parameter-matched concatenation (concat-matched)."
        ),
    )
    args = parser.parse_args()

    if args.condition_residual and args.policy_architecture != "film":
        parser.error("--condition-residual is only valid with --policy-architecture film")
    if args.total_timesteps <= 0:
        raise ValueError("--total-timesteps must be positive")
    if args.eval_freq <= 0:
        raise ValueError("--eval-freq must be positive")
    if args.checkpoint_freq <= 0:
        raise ValueError("--checkpoint-freq must be positive")
    if not 0.0 <= args.design_score_quality_floor <= 1.0:
        raise ValueError("--design-score-quality-floor must be in [0, 1]")
    if not np.isfinite(args.cl_gate_power) or args.cl_gate_power <= 0.0:
        raise ValueError("--cl-gate-power must be finite and positive")
    if not np.isfinite(args.cl_violation_penalty) or args.cl_violation_penalty < 0.0:
        raise ValueError("--cl-violation-penalty must be finite and non-negative")
    if not np.isfinite(args.area_violation_penalty) or args.area_violation_penalty < 0.0:
        raise ValueError("--area-violation-penalty must be finite and non-negative")
    if args.learning_rate_start <= 0.0 or args.learning_rate_end <= 0.0:
        raise ValueError("Learning rates must be positive")
    run_name = str(args.run_name or f"seed_{int(args.seed)}")
    results_dir = Path(args.results_root) / run_name
    models_dir = Path(args.models_root) / run_name
    if results_dir.exists() or models_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing run '{run_name}'. "
            "Choose a different --run-name or archive the existing directory."
        )
    results_dir.mkdir(parents=True, exist_ok=False)
    models_dir.mkdir(parents=True, exist_ok=False)

    design_score_quality_floor = float(args.design_score_quality_floor)
    reward_mode = str(args.reward_mode)
    cl_gate_power = float(args.cl_gate_power)
    condition_residual = bool(args.condition_residual)
    constraint_combination = str(args.constraint_combination)
    cl_violation_penalty = float(args.cl_violation_penalty)
    area_violation_penalty = float(args.area_violation_penalty)
    learning_rate_start = float(args.learning_rate_start)
    learning_rate_end = float(args.learning_rate_end)
    policy_architecture = str(args.policy_architecture)
    learning_rate_schedule = linear_learning_rate_schedule(
        learning_rate_start,
        learning_rate_end,
    )

    bootstrap_env = make_env(
        weights=ObjectiveWeights(ld_ratio=0.7, area=0.3),
        condition_pool=None,
        sample_condition_on_reset=False,
        reward_mode=reward_mode,
        design_score_quality_floor=design_score_quality_floor,
        constraint_combination=constraint_combination,
        cl_violation_penalty=cl_violation_penalty,
        area_violation_penalty=area_violation_penalty,
        cl_gate_power=cl_gate_power,
    )
    baseline_target_cl = float(bootstrap_env.baseline_cl)

    condition_pool = build_default_condition_pool(baseline_target_cl)

    eval_condition = next(
        cond
        for cond in condition_pool
        if abs(cond.target_cl - baseline_target_cl) < 1e-9
        and abs(cond.ld_ratio - 0.50) < 1e-9
        and abs(cond.area - 0.50) < 1e-9
        and abs(cond.area_min_ratio - 1.01) < 1e-9
        and abs(cond.area_max_ratio - 1.03) < 1e-9
    )

    analysis_env = make_env(
        condition_pool=[eval_condition],
        sample_condition_on_reset=False,
        training=False,
        reward_mode=reward_mode,
        design_score_quality_floor=design_score_quality_floor,
        constraint_combination=constraint_combination,
        cl_violation_penalty=cl_violation_penalty,
        area_violation_penalty=area_violation_penalty,
        cl_gate_power=cl_gate_power,
    )
    train_env = DummyVecEnv([
        lambda: Monitor(
            RecordEpisodeStatistics(
                make_env(
                    condition_pool=condition_pool,
                    sample_condition_on_reset=True,
                    training=True,
                    reward_mode=reward_mode,
                    design_score_quality_floor=design_score_quality_floor,
                    constraint_combination=constraint_combination,
                    cl_violation_penalty=cl_violation_penalty,
                    area_violation_penalty=area_violation_penalty,
                    cl_gate_power=cl_gate_power,
                )
            )
        )
    ])
    train_env.seed(int(args.seed))
    eval_env = make_env(
        condition_pool=[eval_condition],
        sample_condition_on_reset=False,
        training=False,
        reward_mode=reward_mode,
        design_score_quality_floor=design_score_quality_floor,
        constraint_combination=constraint_combination,
        cl_violation_penalty=cl_violation_penalty,
        area_violation_penalty=area_violation_penalty,
        cl_gate_power=cl_gate_power,
    )

    model_filename = POLICY_MODEL_NAMES[policy_architecture]
    model, policy_kwargs = build_training_policy(
        policy_architecture,
        train_env,
        analysis_env,
        condition_residual=condition_residual,
        learning_rate=learning_rate_schedule,
        verbose=1,
        seed=int(args.seed),
        tensorboard_log=str(results_dir / "tensorboard"),
    )

    callback = TrainingLoggerCallback(
        eval_env=eval_env,
        eval_condition=eval_condition,
        eval_freq=int(args.eval_freq),
        verbose=1,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=int(args.checkpoint_freq),
        save_path=str(models_dir / "checkpoints"),
        name_prefix=model_filename,
        save_replay_buffer=False,
        save_vecnormalize=False,
        verbose=1,
    )
    callbacks = CallbackList([callback, checkpoint_callback])

    total_timesteps = int(args.total_timesteps)
    model.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=True)
    model_path = models_dir / model_filename
    model.save(str(model_path))

    training_base_env = train_env.envs[0].unwrapped
    condition_sample_counts = np.asarray(training_base_env.condition_sample_counts, dtype=np.int64)
    reward_config = summarize_reward_config(analysis_env)
    reward_config["condition_sampling"]["balanced_without_replacement"] = True
    policy_parameter_count = int(sum(param.numel() for param in model.policy.parameters()))
    extractor_parameter_count = int(
        sum(param.numel() for param in model.policy.features_extractor.parameters())
    )
    residual_projection = getattr(
        model.policy.features_extractor,
        "condition_residual_projection",
        None,
    )
    residual_parameter_count = int(
        sum(param.numel() for param in residual_projection.parameters())
    ) if residual_projection is not None else 0

    train_summary = {
        "total_timesteps": int(total_timesteps),
        "seed": int(args.seed),
        "run_name": run_name,
        "model_path": str(model_path) + ".zip",
        "eval_freq": int(args.eval_freq),
        "checkpoint_freq": int(args.checkpoint_freq),
        "learning_rate_schedule": {
            "type": "linear",
            "initial_rate": learning_rate_start,
            "final_rate": learning_rate_end,
            "sb3_progress_remaining": "1.0 at start, 0.0 at end",
        },
        "design_score_quality_floor": design_score_quality_floor,
        "reward_mode": reward_mode,
        "cl_gate_power": cl_gate_power,
        "policy_architecture": policy_architecture,
        "condition_residual": condition_residual,
        "constraint_combination": constraint_combination,
        "cl_violation_penalty": cl_violation_penalty,
        "area_violation_penalty": area_violation_penalty,
        "condition_pool": to_serializable(condition_pool),
        "condition_pool_size": int(len(condition_pool)),
        "condition_sampling": {
            "mode": "shuffled_cycle_without_replacement",
            "total_samples": int(np.sum(condition_sample_counts)),
            "minimum_samples_per_condition": int(np.min(condition_sample_counts)) if condition_sample_counts.size else 0,
            "maximum_samples_per_condition": int(np.max(condition_sample_counts)) if condition_sample_counts.size else 0,
            "counts": {
                str(condition_pool[i].name): int(condition_sample_counts[i])
                for i in range(min(len(condition_pool), len(condition_sample_counts)))
            },
        },
        "episodes": int(len(callback.episode_rewards)),
        "mean_reward_last_100": float(np.mean(callback.episode_rewards[-100:])) if callback.episode_rewards else None,
        "best_reward": float(np.max(callback.episode_rewards)) if callback.episode_rewards else None,
        "reward_config": reward_config,
        "policy_kwargs": to_serializable(policy_kwargs),
        "film_policy_kwargs": (
            to_serializable(policy_kwargs) if policy_architecture != "concat-matched" else None
        ),
        "parameter_counts": {
            "policy_total": policy_parameter_count,
            "features_extractor": extractor_parameter_count,
            "condition_residual_projection": residual_parameter_count,
        },
    }
    if isinstance(model.policy.features_extractor, BetaOnlyExtractor):
        inactive = model.policy.features_extractor.inactive_gamma_parameters
        train_summary["parameter_counts"].update(
            inactive_gamma=inactive, policy_effective=policy_parameter_count - inactive
        )
    with (results_dir / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(to_serializable(train_summary), f, ensure_ascii=False, indent=2)

    history = {
        "episode_rewards": callback.episode_rewards,
        "episode_lengths": callback.episode_lengths,
        "episode_audit": callback.episode_audit,
        "eval_history": callback.eval_history,
    }
    with (results_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(to_serializable(history), f, ensure_ascii=False, indent=2)

    print(f"\n========== Conditional PPO ({policy_architecture}) Training Complete ==========")
    print(f"Training condition count: {len(condition_pool)}")
    print(f"Eval target Cl: {eval_condition.target_cl:.4f}")
    print(f"Eval weights: L/D={eval_condition.ld_ratio:.3f}, Area={eval_condition.area:.3f}")
    print(f"Total timesteps: {total_timesteps}")
    print(f"Episodes: {len(callback.episode_rewards)}")
    if callback.episode_rewards:
        print(f"Mean reward (last 100 episodes): {np.mean(callback.episode_rewards[-100:]):.4f}")
        print(f"Best reward: {np.max(callback.episode_rewards):.4f}")
    print(f"Training artifacts saved under {results_dir}")
    print(f"Model saved as {model_path}.zip")
    print("See README.md for the matching evaluation command.")


if __name__ == "__main__":
    main()
