
import csv
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Add parent path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from aero_eval import aero_score_multi_coords


def _to_serializable(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def canonical_reward_mode(reward_mode: str) -> str:
    mode = str(reward_mode or "weighted-sum").strip().lower().replace("_", "-")
    valid_modes = {"weighted-sum", "tchebycheff", "constrained-ld"}
    if mode not in valid_modes:
        raise ValueError(f"Unknown reward_mode '{reward_mode}'. Valid modes: {sorted(valid_modes)}")
    return mode


def canonical_constraint_combination(constraint_combination: str) -> str:
    mode = str(constraint_combination or "multiplicative").strip().lower().replace("_", "-")
    aliases = {
        "multiplicative-gate": "multiplicative",
        "additive-penalty": "additive",
    }
    mode = aliases.get(mode, mode)
    valid_modes = {"multiplicative", "additive"}
    if mode not in valid_modes:
        raise ValueError(
            f"Unknown constraint_combination '{constraint_combination}'. "
            f"Valid modes: {sorted(valid_modes)}"
        )
    return mode


def quality_scalarization_components(
    ld_quality: float,
    area_quality: float,
    ld_weight: float,
    area_weight: float,
    reward_mode: str = "weighted-sum",
) -> Dict[str, float]:
    """Return bounded weighted-sum and normalized Tchebycheff qualities."""

    mode = canonical_reward_mode(reward_mode)
    q_ld = float(np.clip(ld_quality, 0.0, 1.0))
    q_area = float(np.clip(area_quality, 0.0, 1.0))
    weight_total = float(ld_weight + area_weight)
    if weight_total <= 0.0:
        w_ld, w_area = 0.5, 0.5
    else:
        w_ld = float(ld_weight / weight_total)
        w_area = float(area_weight / weight_total)

    weighted_sum = float(np.clip(w_ld * q_ld + w_area * q_area, 0.0, 1.0))
    tchebycheff_weight_scale = float(max(w_ld, w_area, 1e-12))
    tchebycheff_deviation = float(
        max(w_ld * (1.0 - q_ld), w_area * (1.0 - q_area))
        / tchebycheff_weight_scale
    )
    tchebycheff_quality = float(np.clip(1.0 - tchebycheff_deviation, 0.0, 1.0))
    scalarized_quality = tchebycheff_quality if mode == "tchebycheff" else weighted_sum
    return {
        "weighted_sum": weighted_sum,
        "weighted_quality": weighted_sum,
        "tchebycheff_weight_scale": tchebycheff_weight_scale,
        "tchebycheff_deviation": tchebycheff_deviation,
        "tchebycheff_quality": tchebycheff_quality,
        "scalarized_quality": float(scalarized_quality),
    }


@dataclass
class ObjectiveWeights:
    ld_ratio: float = 0.70
    area: float = 0.30

    def normalized(self) -> Tuple[float, float]:
        total = float(self.ld_ratio + self.area)
        if total <= 0.0:
            return 0.5, 0.5
        return float(self.ld_ratio / total), float(self.area / total)


@dataclass
class EpisodeCondition:
    target_cl: float
    ld_ratio: float = 0.70
    area: float = 0.30
    area_min_ratio: float = 1.01
    area_max_ratio: float = 1.03
    name: str = ""

    def normalized_weights(self) -> Tuple[float, float]:
        return ObjectiveWeights(self.ld_ratio, self.area).normalized()

    def signature(self) -> Tuple[float, float, float, float, float]:
        w_ld, w_area = self.normalized_weights()
        return (
            round(float(self.target_cl), 8),
            round(float(w_ld), 8),
            round(float(w_area), 8),
            round(float(self.area_min_ratio), 8),
            round(float(self.area_max_ratio), 8),
        )


class MultiObjectiveAirfoilEnv(gym.Env):
    """
    Conditional CST-parameterized airfoil optimization environment.

    State observation (compact):
        [14 CST params,
         cl_error_rel,
         ld_quality,
         area_quality,
         area_distance_outside,
         best_design_score_normalized]

    Condition observation (normalized around the formal training support):
        [target_cl_scale, L/D preference, target_area_ratio]
        The 135-condition training grid maps every component to [-1, 1].

    Normalized scalarized quality is either the legacy weighted sum or the
    normalized Tchebycheff achievement quality selected by reward_mode.

    Default design score:
        design_score = reward_high * gate_cl * gate_area
                       * (quality_floor + (1-quality_floor) * scalarized_quality)

    Optional additive-constraint design score:
        design_score = reward_high
                       * (quality_floor + (1-quality_floor) * scalarized_quality)
                       - lambda_cl * normalized_cl_violation
                       - lambda_area * normalized_area_violation

    PPO step reward:
        positive best-so-far design-score improvement plus terminal best-score bonus.

    with both ld_quality and area_quality bounded to [0, 1]. The Cl gate
    uses tolerance-normalized violation and retains a small nonzero floor.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        weights: ObjectiveWeights | None = None,
        pareto_tracking: bool = True,
        gamma_cl: float = 1.0,
        cl_gate_power: float = 2.0,
        cl_gate_min: float = 0.05,
        cl_tolerance_rel: float = 0.02,
        area_min_ratio: float = 1.01,
        area_max_ratio: float = 1.03,
        area_score_scale: float = 1.00,
        area_gate_min: float = 0.05,
        area_reward_low: float = 30.0,
        area_reward_high: float = 50.0,
        area_reward_outside_max: float = 25.0,
        area_reward_inside_gamma: float = 2.0,
        area_reward_objective_cap: Optional[float] = None,
        reward_mode: str = "weighted_sum",
        q_area_constraint_floor: float = 49.0,
        alpha_ld: float = 1.0,
        alpha_area: float = 1.0,
        design_score_quality_floor: float = 0.50,
        constraint_combination: str = "multiplicative",
        cl_violation_penalty: float = 25.0,
        area_violation_penalty: float = 25.0,
        design_alpha_index: int = 0,
        track_only_feasible: bool = True,
        max_steps: int = 40,
        early_stop_patience: int = 8,
        max_pareto_size: int = 200,
        add_pareto_bonus: bool = False,
        pareto_bonus: float = 0.02,
        cst_order: int = 6,
        coord_points_per_side: int = 121,
        condition_pool: Optional[Sequence[EpisodeCondition | Dict]] = None,
        sample_condition_on_reset: Optional[bool] = None,
        balanced_condition_sampling: bool = False,
        include_condition_in_observation: bool = True,
        param_margin: float = 0.08,
        action_scale: float = 0.01,
        random_start: bool = False,
        reset_noise_scale: float = 0.0,
        # ===== 新增：L/D 归一化参数 =====
        ld_log_q05: float = 3.90,
        ld_log_q95: float = 4.80,
        ld_clip_max: float = 1.0e4,
        invalid_aero_penalty: float = -50.0,
        retain_solution_history: bool = True,
    ):
        super().__init__()

        self.weights = weights or ObjectiveWeights()
        self.pareto_tracking = bool(pareto_tracking)
        self.track_only_feasible = bool(track_only_feasible)
        self.gamma_cl = float(max(gamma_cl, 0.0))
        self.cl_gate_power = float(cl_gate_power)
        if not np.isfinite(self.cl_gate_power) or self.cl_gate_power <= 0.0:
            raise ValueError("cl_gate_power must be finite and positive")
        self.cl_gate_min = float(np.clip(cl_gate_min, 0.0, 1.0))
        self.cl_tolerance_rel = float(cl_tolerance_rel)
        self.area_min_ratio = float(area_min_ratio)
        self.area_max_ratio = float(area_max_ratio)
        self.area_score_scale = float(max(area_score_scale, 1e-6))
        self.area_gate_min = float(np.clip(area_gate_min, 0.0, 1.0))
        self.area_reward_low = float(area_reward_low)
        self.area_reward_high = float(max(area_reward_high, area_reward_low + 1e-6))
        self.area_reward_outside_max = float(max(0.0, min(area_reward_outside_max, self.area_reward_low - 1e-6)))
        self.area_reward_inside_gamma = float(max(area_reward_inside_gamma, 1e-6))
        self.area_reward_objective_cap = None if area_reward_objective_cap is None else float(area_reward_objective_cap)
        self.reward_mode = canonical_reward_mode(reward_mode)
        self.q_area_constraint_floor = float(q_area_constraint_floor)
        self.alpha_ld = float(alpha_ld)
        self.alpha_area = float(alpha_area)
        self.design_score_quality_floor = float(np.clip(design_score_quality_floor, 0.0, 1.0))
        self.constraint_combination = canonical_constraint_combination(constraint_combination)
        self.cl_violation_penalty = float(cl_violation_penalty)
        self.area_violation_penalty = float(area_violation_penalty)
        if not np.isfinite(self.cl_violation_penalty) or self.cl_violation_penalty < 0.0:
            raise ValueError("cl_violation_penalty must be finite and non-negative")
        if not np.isfinite(self.area_violation_penalty) or self.area_violation_penalty < 0.0:
            raise ValueError("area_violation_penalty must be finite and non-negative")
        self.design_alpha_index = int(design_alpha_index)
        self.max_steps = int(max_steps)
        self.early_stop_patience = int(max(0, early_stop_patience))
        self.max_pareto_size = int(max_pareto_size)
        self.add_pareto_bonus = bool(add_pareto_bonus)
        self.pareto_bonus = float(pareto_bonus)
        self.cst_order = int(cst_order)
        self.n_weights = self.cst_order + 1
        self.coord_points_per_side = int(coord_points_per_side)
        self.include_condition_in_observation = bool(include_condition_in_observation)
        self.param_margin = float(param_margin)
        self.action_scale = float(action_scale)
        self.random_start = bool(random_start)
        self.reset_noise_scale = float(max(0.0, reset_noise_scale))

        # ===== L/D robust normalization config =====
        self.ld_log_q05 = float(ld_log_q05)
        self.ld_log_q95 = float(ld_log_q95)
        if self.ld_log_q95 <= self.ld_log_q05:
            self.ld_log_q95 = self.ld_log_q05 + 1e-3
        self.ld_clip_max = float(max(ld_clip_max, 1.0))
        self.invalid_aero_penalty = float(invalid_aero_penalty)

        self.reward_low = 0.0
        self.reward_high = 50.0
        self._eps = 1e-8

        self.baseline_upper, self.baseline_lower = self._fit_baseline_naca2412()
        self.baseline = np.concatenate([self.baseline_upper, self.baseline_lower]).astype(np.float32)

        self.param_low = (self.baseline - self.param_margin).astype(np.float32)
        self.param_high = (self.baseline + self.param_margin).astype(np.float32)
        self.param_low[self.n_weights - 1] = max(self.param_low[self.n_weights - 1], -0.01)
        self.param_high[-1] = min(self.param_high[-1], 0.01)

        self.action_scale_vec = np.full(2 * self.n_weights, self.action_scale, dtype=np.float32)
        self.action_space = spaces.Box(
            low=-np.ones(2 * self.n_weights, dtype=np.float32),
            high=np.ones(2 * self.n_weights, dtype=np.float32),
            dtype=np.float32,
        )

        # The optimization objective is explicitly single-point L/D at 4 degrees.
        # Off-design polar sweeps belong in post-processing, not the training loop.
        self.cruise_alphas = np.array([4.0], dtype=np.float32)
        if not (0 <= self.design_alpha_index < len(self.cruise_alphas)):
            raise ValueError("design_alpha_index is outside cruise_alphas")
        if not np.isclose(float(self.cruise_alphas[self.design_alpha_index]), 4.0):
            raise ValueError("The formal optimization objective must use alpha=4 degrees")

        self.current_step = 0
        self.params: np.ndarray | None = None
        self.episode_history: List[Dict] = []
        self.pareto_front: List[Dict] = []
        self.all_evaluated_solutions: List[Dict] = []
        self.retain_solution_history = retain_solution_history
        self.initial_design_score = -np.inf
        self.best_design_score = -np.inf
        self.best_design_objectives: Optional[Dict] = None
        self.best_design_params: Optional[np.ndarray] = None
        self.no_improve_steps = 0
        self.aero_evaluation_count = 0
        self.aero_solver_call_count = 0
        self.aero_failure_count = 0
        self.aero_source_counts: Dict[str, int] = {}

        baseline_objectives = self._evaluate_params(self.baseline)
        if not bool(baseline_objectives.get("aero_valid", False)):
            reason = baseline_objectives.get("aero_failure_reason", "unknown aerodynamic failure")
            raise RuntimeError(
                "Baseline XFOIL evaluation failed; refusing to initialize a formal "
                f"training environment. Reason: {reason}"
            )
        self.baseline_cl = float(baseline_objectives["cl_cruise"]) if np.isfinite(baseline_objectives["cl_cruise"]) else 0.0
        self.target_cl = float(self.baseline_cl)
        self.baseline_ld = float(baseline_objectives["ld_mean"]) if np.isfinite(baseline_objectives["ld_mean"]) else 1.0
        self.baseline_area = float(baseline_objectives["area"])

        self.default_condition = EpisodeCondition(
            target_cl=float(self.baseline_cl),
            ld_ratio=float(self.weights.ld_ratio),
            area=float(self.weights.area),
            area_min_ratio=float(area_min_ratio),
            area_max_ratio=float(area_max_ratio),
            name="default",
        )
        self.current_condition = self._canonicalize_condition(self.default_condition)
        self.current_condition_index: Optional[int] = None

        self.condition_pool: List[EpisodeCondition] = [
            self._canonicalize_condition(cond) for cond in (condition_pool or [])
        ]
        if sample_condition_on_reset is None:
            sample_condition_on_reset = len(self.condition_pool) > 0
        self.sample_condition_on_reset = bool(sample_condition_on_reset)
        self.balanced_condition_sampling = bool(balanced_condition_sampling)
        self._condition_order = np.empty(0, dtype=np.int64)
        self._condition_cursor = 0
        self.condition_sample_counts = np.zeros(len(self.condition_pool), dtype=np.int64)

        self._apply_condition(self.current_condition)

        self.state_obs_dim = 2 * self.n_weights + 5
        self.condition_dim = 3 if self.include_condition_in_observation else 0
        obs_dim = self.state_obs_dim + self.condition_dim
        obs_low = np.full(obs_dim, -10.0, dtype=np.float32)
        obs_high = np.full(obs_dim, 10.0, dtype=np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

    @staticmethod
    def _class_function(x: np.ndarray) -> np.ndarray:
        return np.sqrt(np.clip(x, 0.0, 1.0)) * (1.0 - np.clip(x, 0.0, 1.0))

    def _bernstein_basis(self, x: np.ndarray) -> np.ndarray:
        n = self.cst_order
        basis = []
        for i in range(n + 1):
            coeff = math.comb(n, i)
            basis.append(coeff * (x ** i) * ((1.0 - x) ** (n - i)))
        return np.asarray(basis, dtype=float)

    def _cst_surface(self, weights: np.ndarray, x: np.ndarray) -> np.ndarray:
        return self._class_function(x) * np.dot(weights, self._bernstein_basis(x))

    def _weights_to_coords(self, params: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        upper_w = np.asarray(params[: self.n_weights], dtype=float)
        lower_w = np.asarray(params[self.n_weights :], dtype=float)
        beta = np.linspace(0.0, np.pi, self.coord_points_per_side)
        x = 0.5 * (1.0 - np.cos(beta))
        yu = self._cst_surface(upper_w, x)
        yl = self._cst_surface(lower_w, x)
        return x, x.copy(), yu, x.copy(), yl

    def _coords_for_solver(self, params: np.ndarray) -> np.ndarray:
        x, xu, yu, xl, yl = self._weights_to_coords(params)
        coords = np.column_stack(
            [
                np.concatenate([xu[::-1], xl[1:]]),
                np.concatenate([yu[::-1], yl[1:]]),
            ]
        )
        return coords

    def _fit_surface_cst(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        C = self._class_function(x)
        B = self._bernstein_basis(x).T
        A = (C[:, None]) * B
        w, *_ = np.linalg.lstsq(A, y, rcond=None)
        return w.astype(float)

    def _fit_baseline_naca2412(self) -> Tuple[np.ndarray, np.ndarray]:
        m, p, t = 0.02, 0.4, 0.12
        beta = np.linspace(0.0, np.pi, self.coord_points_per_side)
        x = 0.5 * (1.0 - np.cos(beta))
        yt = 5.0 * t * (
            0.2969 * np.sqrt(np.maximum(x, 1e-8))
            - 0.1260 * x
            - 0.3516 * x**2
            + 0.2843 * x**3
            - 0.1015 * x**4
        )
        yc = np.where(
            x < p,
            m / (p**2) * (2.0 * p * x - x**2),
            m / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
        )
        dyc_dx = np.where(
            x < p,
            2.0 * m / (p**2) * (p - x),
            2.0 * m / ((1.0 - p) ** 2) * (p - x),
        )
        theta = np.arctan(dyc_dx)
        yu = yc + yt * np.cos(theta)
        yl = yc - yt * np.cos(theta)
        upper_w = self._fit_surface_cst(x, yu)
        lower_w = self._fit_surface_cst(x, yl)
        return upper_w, lower_w

    @staticmethod
    def _polygon_area(coords: np.ndarray) -> float:
        arr = np.asarray(coords, dtype=float)
        x = arr[:, 0]
        y = arr[:, 1]
        if np.linalg.norm(arr[0] - arr[-1]) > 1e-10:
            x = np.r_[x, x[0]]
            y = np.r_[y, y[0]]
        return float(0.5 * abs(np.sum(x[:-1] * y[1:] - y[:-1] * x[1:])))

    def _normalize_ld_quality(self, ld_mean: float) -> Tuple[float, float, float]:
        """
        Robustly normalize raw L/D. ``ld_norm01`` is the formal [0, 1]
        training quality; ``q_ld_legacy`` preserves the historical 0-50
        reporting scale for existing analysis artifacts.
        """
        if ld_mean is None or (not np.isfinite(ld_mean)) or ld_mean <= 0.0:
            return float(self.reward_low), 0.0, float("nan")

        ld_clipped = min(float(ld_mean), self.ld_clip_max)
        ld_log = float(np.log1p(ld_clipped))

        ld_norm01 = (ld_log - self.ld_log_q05) / (self.ld_log_q95 - self.ld_log_q05 + self._eps)
        ld_norm01 = float(np.clip(ld_norm01, 0.0, 1.0))

        q_ld = self.reward_low + (self.reward_high - self.reward_low) * ld_norm01
        return float(q_ld), float(ld_norm01), float(ld_log)

    def _canonicalize_condition(self, condition: EpisodeCondition | Dict | None) -> EpisodeCondition:
        if condition is None:
            return EpisodeCondition(
                target_cl=float(self.baseline_cl),
                ld_ratio=float(self.weights.ld_ratio),
                area=float(self.weights.area),
                area_min_ratio=float(self.area_min_ratio),
                area_max_ratio=float(self.area_max_ratio),
            )
        if isinstance(condition, EpisodeCondition):
            cond = condition
        elif isinstance(condition, dict):
            cond = EpisodeCondition(
                target_cl=float(condition.get("target_cl", self.baseline_cl)),
                ld_ratio=float(condition.get("ld_ratio", condition.get("weight_ld", self.weights.ld_ratio))),
                area=float(condition.get("area", condition.get("weight_area", self.weights.area))),
                area_min_ratio=float(condition.get("area_min_ratio", self.default_condition.area_min_ratio)),
                area_max_ratio=float(condition.get("area_max_ratio", self.default_condition.area_max_ratio)),
                name=str(condition.get("name", "")),
            )
        else:
            raise TypeError("condition must be EpisodeCondition, dict, or None")

        area_min_ratio = float(cond.area_min_ratio)
        area_max_ratio = float(cond.area_max_ratio)
        if area_max_ratio <= area_min_ratio:
            area_max_ratio = area_min_ratio + 1e-3

        return EpisodeCondition(
            target_cl=float(cond.target_cl),
            ld_ratio=float(cond.ld_ratio),
            area=float(cond.area),
            area_min_ratio=area_min_ratio,
            area_max_ratio=area_max_ratio,
            name=str(cond.name),
        )

    def _apply_condition(self, condition: EpisodeCondition | Dict | None) -> EpisodeCondition:
        cond = self._canonicalize_condition(condition)
        self.current_condition = cond
        self.weights = ObjectiveWeights(ld_ratio=float(cond.ld_ratio), area=float(cond.area))
        self.target_cl = float(cond.target_cl)
        self.area_min_ratio = float(cond.area_min_ratio)
        self.area_max_ratio = float(cond.area_max_ratio)
        self.area_min = float(self.baseline_area * self.area_min_ratio)
        self.area_max = float(self.baseline_area * self.area_max_ratio)
        self.area_center = 0.5 * (self.area_min + self.area_max)
        self.area_interval = max(self.area_max - self.area_min, 1e-8)
        return cond

    def set_condition(self, condition: EpisodeCondition | Dict):
        self.current_condition_index = None
        return self._apply_condition(condition)

    def set_condition_pool(self, condition_pool: Sequence[EpisodeCondition | Dict], sample_on_reset: bool = True):
        self.condition_pool = [self._canonicalize_condition(cond) for cond in condition_pool]
        self.sample_condition_on_reset = bool(sample_on_reset)
        self._condition_order = np.empty(0, dtype=np.int64)
        self._condition_cursor = 0
        self.condition_sample_counts = np.zeros(len(self.condition_pool), dtype=np.int64)

    def _reset_balanced_condition_order(self) -> None:
        self._condition_order = np.empty(0, dtype=np.int64)
        self._condition_cursor = 0

    def _next_condition_index(self) -> int:
        rng = getattr(self, "np_random", np.random.default_rng())
        if not self.balanced_condition_sampling:
            return int(rng.integers(0, len(self.condition_pool)))
        if self._condition_cursor >= len(self._condition_order):
            self._condition_order = np.asarray(rng.permutation(len(self.condition_pool)), dtype=np.int64)
            self._condition_cursor = 0
        idx = int(self._condition_order[self._condition_cursor])
        self._condition_cursor += 1
        return idx

    def sample_condition(self) -> EpisodeCondition:
        if not self.condition_pool:
            self.current_condition_index = None
            return self._apply_condition(self.current_condition)
        idx = self._next_condition_index()
        self.current_condition_index = idx
        self.condition_sample_counts[idx] += 1
        return self._apply_condition(self.condition_pool[idx])

    def _get_condition_vector(self) -> np.ndarray:
        if not self.include_condition_in_observation:
            return np.zeros(0, dtype=np.float32)
        w_ld, _ = self.current_condition.normalized_weights()
        target_cl_scale = float(self.current_condition.target_cl) / max(abs(self.baseline_cl), self._eps)
        area_target_ratio = 0.5 * (
            float(self.current_condition.area_min_ratio) + float(self.current_condition.area_max_ratio)
        )
        return np.array(
            [
                (target_cl_scale - 1.00) / 0.04,
                (float(w_ld) - 0.50) / 0.40,
                (area_target_ratio - 1.02) / 0.01,
            ],
            dtype=np.float32,
        )

    def _condition_signature(self, data: Dict) -> Tuple[float, float, float, float, float]:
        return (
            round(float(data.get("target_cl", self.target_cl)), 8),
            round(float(data.get("ld_weight", self.weights.normalized()[0])), 8),
            round(float(data.get("area_weight", self.weights.normalized()[1])), 8),
            round(float(data.get("area_min_ratio", self.area_min_ratio)), 8),
            round(float(data.get("area_max_ratio", self.area_max_ratio)), 8),
        )

    def _evaluate_params(self, params: np.ndarray) -> Dict[str, float]:
        coords = self._coords_for_solver(params)

        try:
            cls_cruise, cds_cruise, lds_cruise, aero_metadata = aero_score_multi_coords(
                coords,
                alphas=self.cruise_alphas,
                reynolds=1.0e6,
                mach=0.0,
                return_metadata=True,
            )
            self.aero_evaluation_count += 1
            self.aero_solver_call_count += len(aero_metadata)
            for item in aero_metadata:
                source = str(item.get("source", "unknown"))
                self.aero_source_counts[source] = self.aero_source_counts.get(source, 0) + 1
            cls_cruise = np.asarray(cls_cruise, dtype=float)
            cds_cruise = np.asarray(cds_cruise, dtype=float)
            lds_cruise = np.asarray(lds_cruise, dtype=float)
        except Exception as exc:
            self.aero_evaluation_count += 1
            self.aero_solver_call_count += len(self.cruise_alphas)
            self.aero_failure_count += 1
            aero_metadata = []
            aero_failure_reason = f"{type(exc).__name__}: {exc}"
            cls_cruise = np.full(len(self.cruise_alphas), np.nan, dtype=float)
            cds_cruise = np.full(len(self.cruise_alphas), np.nan, dtype=float)
            lds_cruise = np.full(len(self.cruise_alphas), np.nan, dtype=float)

        if 0 <= self.design_alpha_index < len(cls_cruise):
            cl_cruise = float(cls_cruise[self.design_alpha_index])
        else:
            cl_cruise = float("nan")

        if 0 <= self.design_alpha_index < len(cds_cruise):
            cd_cruise = float(cds_cruise[self.design_alpha_index])
        else:
            cd_cruise = float("nan")

        if 0 <= self.design_alpha_index < len(lds_cruise):
            ld_design_alpha = float(lds_cruise[self.design_alpha_index])
            design_alpha = float(self.cruise_alphas[self.design_alpha_index])
        else:
            ld_design_alpha = float("nan")
            design_alpha = float("nan")

        finite_lds = lds_cruise[np.isfinite(lds_cruise)]
        ld_multi_alpha_mean = float(np.mean(finite_lds)) if finite_lds.size > 0 else float("nan")
        ld_mean = float(ld_design_alpha)

        area = self._polygon_area(coords)

        q_ld, ld_norm01, ld_log = self._normalize_ld_quality(ld_mean)

        baseline_ld = max(float(getattr(self, "baseline_ld", 1.0)), 1e-8)
        if np.isfinite(ld_mean):
            ld_ratio_to_baseline = float(ld_mean / baseline_ld)
            ld_relative_improvement = float((ld_mean - baseline_ld) / baseline_ld)
        else:
            ld_ratio_to_baseline = float("nan")
            ld_relative_improvement = float("nan")

        aero_valid = bool(np.isfinite(cl_cruise) and np.isfinite(cd_cruise) and np.isfinite(ld_mean))

        return {
            "cl_cruise": float(cl_cruise),
            "cd_cruise": float(cd_cruise),
            "ld_mean": float(ld_mean),
            "ld_at_design_alpha": float(ld_design_alpha),
            "ld_design_alpha": float(ld_design_alpha),
            "ld_multi_alpha_mean": float(ld_multi_alpha_mean),
            "design_alpha": float(design_alpha),
            "reynolds": 1.0e6,
            "mach": 0.0,
            "aero_metadata": _to_serializable(aero_metadata),
            "aero_failure_reason": locals().get("aero_failure_reason", ""),
            "aero_evaluation_count": int(self.aero_evaluation_count),
            "aero_solver_call_count": int(self.aero_solver_call_count),
            "aero_failure_count": int(self.aero_failure_count),
            "aero_source_counts": dict(self.aero_source_counts),
            "ld_normalized": float(q_ld),  # Historical 0-50 reporting scale.
            "ld_norm01": float(ld_norm01),
            "ld_quality": float(ld_norm01),
            "ld_log": float(ld_log),
            "ld_ratio_to_baseline": float(ld_ratio_to_baseline),
            "ld_relative_improvement": float(ld_relative_improvement),
            "area": float(area),
            "aero_valid": bool(aero_valid),
        }

    def _cl_gate_from_error(self, cl_error_rel: float) -> Tuple[float, float, float]:
        """Return (gate, raw violation, tolerance-normalized violation)."""
        if not np.isfinite(cl_error_rel):
            return 0.0, float("inf"), float("inf")
        cl_error_abs = abs(float(cl_error_rel))
        cl_violation = max(0.0, cl_error_abs - self.cl_tolerance_rel)
        cl_violation_normalized = cl_violation / max(self.cl_tolerance_rel, self._eps)
        gate = self.cl_gate_min + (1.0 - self.cl_gate_min) * np.exp(
            -self.gamma_cl * cl_violation_normalized**self.cl_gate_power
        )
        return float(gate), float(cl_violation), float(cl_violation_normalized)

    def _area_quality_from_score(self, q_area: float) -> float:
        """Map the raw area score to a bounded quality in [0, 1]."""
        span = max(self.area_reward_high - self.area_reward_low, self._eps)
        return float(np.clip((float(q_area) - self.area_reward_low) / span, 0.0, 1.0))

    def _target_area_components(self, area: float) -> Dict[str, float | bool]:
        """Score closeness to the requested area centre and gate interval violations.

        The interval midpoint is the preferred structural-area target.  The
        interval itself remains an engineering constraint independent of the
        user-supplied objective weights.  A small gate floor preserves a
        learning signal for conditions whose initial design is far outside.
        """

        interval = max(self.area_interval, self._eps)
        half_width = max(0.5 * interval, self._eps)
        target_error_normalized = (float(area) - self.area_center) / half_width
        target_error_abs = abs(target_error_normalized)
        area_feasible = bool(target_error_abs <= 1.0 + 1e-12)
        distance_outside = max(0.0, target_error_abs - 1.0)
        gate_area = float(
            self.area_gate_min
            + (1.0 - self.area_gate_min)
            * np.exp(-((distance_outside / self.area_score_scale) ** 2))
        )

        target_quality = float(np.clip(1.0 - target_error_normalized**2, 0.0, 1.0))
        if area_feasible:
            q_area = float(
                self.area_reward_low
                + (self.area_reward_high - self.area_reward_low) * target_quality
            )
        else:
            q_area = float(self.area_reward_outside_max * gate_area)

        return {
            "area_target": float(self.area_center),
            "area_half_width": float(half_width),
            "area_target_error_normalized": float(target_error_normalized),
            "area_target_error_abs": float(target_error_abs),
            "area_distance_outside": float(distance_outside),
            "area_feasible": bool(area_feasible),
            "gate_area": float(gate_area),
            "q_area": float(q_area),
            "area_quality": float(self._area_quality_from_score(q_area)),
        }

    def _evaluate_objectives(self) -> Dict[str, float]:
        objectives = self._evaluate_params(self.params)

        cl_cruise = float(objectives["cl_cruise"])
        if np.isfinite(cl_cruise):
            cl_error_rel = (cl_cruise - self.target_cl) / max(abs(self.target_cl), 1e-8)
            gate_cl, cl_violation, cl_violation_normalized = self._cl_gate_from_error(cl_error_rel)
            is_feasible_gate = bool(cl_violation <= 0.0)
        else:
            cl_error_rel = float("inf")
            cl_violation = float("inf")
            cl_violation_normalized = float("inf")
            gate_cl = 0.0
            is_feasible_gate = False

        area = float(objectives["area"])
        interval = max(self.area_interval, 1e-8)
        area_position = (area - self.area_min) / interval
        area_center_offset = (area - self.area_center) / interval
        area_low_violation = max(0.0, (self.area_min - area) / interval)
        area_high_violation = max(0.0, (area - self.area_max) / interval)
        area_components = self._target_area_components(area)
        area_distance_outside = float(area_components["area_distance_outside"])
        q_area = float(area_components["q_area"])
        area_score_raw = float(q_area / max(self.area_reward_high, self._eps))
        area_quality = float(area_components["area_quality"])

        w_ld, w_area = self.weights.normalized()
        objectives.update(
            {
                "cl_error_rel": float(cl_error_rel),
                "cl_violation": float(cl_violation),
                "cl_violation_normalized": float(cl_violation_normalized),
                "gate_cl": float(gate_cl),
                "gate_area": float(area_components["gate_area"]),
                "gate_total": float(gate_cl * float(area_components["gate_area"])),
                "is_cl_feasible": bool(is_feasible_gate),
                "is_feasible_gate": bool(is_feasible_gate),
                "is_area_feasible": bool(area_components["area_feasible"]),
                "is_engineering_feasible": bool(is_feasible_gate and bool(area_components["area_feasible"])),
                "target_cl": float(self.target_cl),
                "area_min": float(self.area_min),
                "area_max": float(self.area_max),
                "area_target": float(area_components["area_target"]),
                "area_target_ratio": float(self.area_center / max(abs(self.baseline_area), self._eps)),
                "area_half_width": float(area_components["area_half_width"]),
                "area_half_width_ratio": float(
                    float(area_components["area_half_width"]) / max(abs(self.baseline_area), self._eps)
                ),
                "area_target_error_normalized": float(area_components["area_target_error_normalized"]),
                "area_target_error_abs": float(area_components["area_target_error_abs"]),
                "area_min_ratio": float(self.area_min_ratio),
                "area_max_ratio": float(self.area_max_ratio),
                "area_position": float(area_position),
                "area_center_offset": float(area_center_offset),
                "area_low_violation": float(area_low_violation),
                "area_high_violation": float(area_high_violation),
                "area_distance_outside": float(area_distance_outside),
                "area_score_raw": float(area_score_raw),
                "area_quality": float(area_quality),
                "area_reward_low": float(self.area_reward_low),
                "area_reward_high": float(self.area_reward_high),
                "area_reward_outside_max": float(self.area_reward_outside_max),
                "area_gate_min": float(self.area_gate_min),
                "area_reward_inside_gamma": float(self.area_reward_inside_gamma),
                "q_area": float(q_area),
                "area_error_rel": float((area - self.baseline_area) / max(abs(self.baseline_area), 1e-8)),
                "ld_weight": float(w_ld),
                "area_weight": float(w_area),
                "condition_name": self.current_condition.name or "",
            }
        )
        return objectives

    def _get_observation(self, objectives: Dict) -> np.ndarray:
        best_score = float(getattr(self, "best_design_score", 0.0))
        if not np.isfinite(best_score):
            best_score = 0.0
        best_score_normalized = float(np.clip(best_score / max(self.reward_high, self._eps), -10.0, 10.0))
        state_obs = np.concatenate(
            [
                self.params.astype(np.float32),
                np.array(
                    [
                        objectives["cl_error_rel"] if np.isfinite(objectives["cl_error_rel"]) else 10.0,
                        objectives["ld_norm01"],
                        objectives["area_quality"],
                        objectives["area_distance_outside"],
                        best_score_normalized,
                    ],
                    dtype=np.float32,
                ),
            ]
        )
        if not self.include_condition_in_observation:
            return state_obs
        condition_obs = self._get_condition_vector()
        return np.concatenate([state_obs, condition_obs]).astype(np.float32)

    def _pareto_key(self, point: Dict) -> Tuple[Tuple[float, float, float, float, float], float, float]:
        return (
            self._condition_signature(point),
            round(float(point["ld_mean"]), 8) if np.isfinite(point["ld_mean"]) else -999999.0,
            round(float(point["q_area"]), 8),
        )

    def _sort_front(self, points: List[Dict]) -> List[Dict]:
        return sorted(
            points,
            key=lambda x: (
                self._condition_signature(x),
                float(x["ld_mean"]) if np.isfinite(x["ld_mean"]) else -999999.0,
                float(x["q_area"]),
            ),
        )

    def _deduplicate_front(self, points: List[Dict]) -> List[Dict]:
        dedup: List[Dict] = []
        seen = set()
        for point in self._sort_front(points):
            key = self._pareto_key(point)
            if key not in seen:
                dedup.append(point)
                seen.add(key)
        return dedup

    def _thin_pareto_front(self, points: List[Dict]) -> List[Dict]:
        if self.max_pareto_size is None or self.max_pareto_size <= 0:
            return points
        if len(points) <= self.max_pareto_size:
            return points
        idx = np.linspace(0, len(points) - 1, self.max_pareto_size).round().astype(int)
        idx = np.unique(idx)
        return [points[i] for i in idx]

    def _calculate_reward(self, objectives: Dict) -> Tuple[float, Dict[str, float]]:
        w_ld, w_area = self.weights.normalized()

        ld_quality = float(np.clip(objectives["ld_norm01"], 0.0, 1.0))
        q_area_objective = float(objectives["q_area"])
        if self.area_reward_objective_cap is not None:
            q_area_objective = min(q_area_objective, float(self.area_reward_objective_cap))
        area_quality = self._area_quality_from_score(q_area_objective)
        ld_term = self.alpha_ld * ld_quality
        area_term = self.alpha_area * area_quality

        scalarization = quality_scalarization_components(
            ld_quality=float(np.clip(ld_term, 0.0, 1.0)),
            area_quality=float(np.clip(area_term, 0.0, 1.0)),
            ld_weight=w_ld,
            area_weight=w_area,
            reward_mode=self.reward_mode,
        )
        weighted_sum = float(scalarization["weighted_sum"])
        weighted_quality = float(scalarization["weighted_quality"])
        scalarized_quality = float(scalarization["scalarized_quality"])
        q_area = float(objectives["q_area"])
        ld_mean = float(objectives["ld_mean"])
        ld_raw_term = ld_mean if np.isfinite(ld_mean) else -100.0
        cl_error_abs = abs(float(objectives["cl_error_rel"])) if np.isfinite(objectives["cl_error_rel"]) else 10.0
        q_area_shortfall = max(0.0, float(self.q_area_constraint_floor) - q_area)
        area_ready = bool(q_area >= float(self.q_area_constraint_floor))
        feasible_cl = bool(objectives["is_feasible_gate"])
        reward_stage = (
            "normalized_tchebycheff_quality"
            if self.reward_mode == "tchebycheff"
            else "normalized_weighted_quality"
        )
        design_score_quality = 0.0
        base_quality = float(
            self.design_score_quality_floor
            + (1.0 - self.design_score_quality_floor) * scalarized_quality
        )
        unconstrained_design_score = float(self.reward_high * base_quality)
        cl_penalty = 0.0
        area_penalty = 0.0
        constraint_penalty_total = 0.0
        raw_additive_design_score = unconstrained_design_score

        if not bool(objectives["aero_valid"]):
            design_score = float(self.invalid_aero_penalty)
            reward_stage = "invalid_aero"
            used_invalid_penalty = True
        else:
            if self.reward_mode == "constrained-ld":
                if feasible_cl and area_ready:
                    design_score = (
                        100.0
                        + ld_raw_term
                        + 0.001 * min(q_area, float(self.q_area_constraint_floor))
                        - 0.05 * cl_error_abs
                    )
                    reward_stage = "feasible_area_ready_ld"
                elif feasible_cl:
                    design_score = (
                        50.0
                        + q_area
                        + 0.05 * max(ld_raw_term, 0.0)
                        - 2.0 * q_area_shortfall
                        - 0.05 * cl_error_abs
                    )
                    reward_stage = "feasible_area_recovery"
                else:
                    design_score = (
                        -25.0
                        + 75.0 * float(objectives["gate_cl"])
                        + 0.10 * q_area
                        + 0.01 * max(ld_raw_term, 0.0)
                    )
                    reward_stage = "cl_recovery"
            else:
                if self.constraint_combination == "additive":
                    cl_penalty = float(
                        self.cl_violation_penalty
                        * max(0.0, float(objectives["cl_violation_normalized"]))
                    )
                    area_penalty = float(
                        self.area_violation_penalty
                        * max(0.0, float(objectives["area_distance_outside"]))
                    )
                    constraint_penalty_total = float(cl_penalty + area_penalty)
                    raw_additive_design_score = float(
                        unconstrained_design_score - constraint_penalty_total
                    )
                    design_score_quality = base_quality
                    design_score = float(
                        max(raw_additive_design_score, self.invalid_aero_penalty + self._eps)
                    )
                    reward_stage = f"{reward_stage}_additive_constraints"
                else:
                    design_score_quality = float(objectives["gate_total"]) * base_quality
                    design_score = float(self.reward_high * design_score_quality)
            used_invalid_penalty = False
            if self.add_pareto_bonus and self._is_pareto_improvement(objectives):
                design_score += self.pareto_bonus

        components = {
            "reward_mode": str(self.reward_mode),
            "constraint_combination": str(self.constraint_combination),
            "reward_stage": str(reward_stage),
            "ld_weight": float(w_ld),
            "area_weight": float(w_area),
            "target_cl": float(self.target_cl),
            "area_min_ratio": float(self.area_min_ratio),
            "area_max_ratio": float(self.area_max_ratio),
            "alpha_ld": float(self.alpha_ld),
            "alpha_area": float(self.alpha_area),
            "design_score_quality_floor": float(self.design_score_quality_floor),

            # L/D related
            "ld_mean": float(objectives["ld_mean"]),
            "ld_design_alpha": float(objectives["ld_design_alpha"]),
            "ld_multi_alpha_mean": float(objectives["ld_multi_alpha_mean"]),
            "design_alpha": float(objectives["design_alpha"]),
            "ld_log": float(objectives["ld_log"]),
            "ld_norm01": float(objectives["ld_norm01"]),
            "ld_quality": float(ld_quality),
            "ld_normalized": float(objectives["ld_normalized"]),
            "ld_ratio_to_baseline": float(objectives["ld_ratio_to_baseline"]),
            "ld_relative_improvement": float(objectives["ld_relative_improvement"]),

            # Area related
            "q_area": float(objectives["q_area"]),
            "q_area_objective": float(q_area_objective),
            "area_quality": float(area_quality),
            "q_area_constraint_floor": float(self.q_area_constraint_floor),
            "q_area_shortfall": float(q_area_shortfall),
            "area_ready": bool(area_ready),
            "area_score_raw": float(objectives["area_score_raw"]),
            "area_reward_low": float(objectives["area_reward_low"]),
            "area_reward_high": float(objectives["area_reward_high"]),
            "area_reward_objective_cap": (
                None if self.area_reward_objective_cap is None else float(self.area_reward_objective_cap)
            ),
            "area_reward_outside_max": float(objectives["area_reward_outside_max"]),
            "area_reward_inside_gamma": float(objectives["area_reward_inside_gamma"]),
            "area_position": float(objectives["area_position"]),
            "area_center_offset": float(objectives["area_center_offset"]),
            "area_distance_outside": float(objectives["area_distance_outside"]),
            "area_target": float(objectives["area_target"]),
            "area_target_ratio": float(objectives["area_target_ratio"]),
            "area_half_width_ratio": float(objectives["area_half_width_ratio"]),
            "area_target_error_normalized": float(objectives["area_target_error_normalized"]),
            "is_area_feasible": bool(objectives["is_area_feasible"]),
            "is_engineering_feasible": bool(objectives["is_engineering_feasible"]),

            # Reward composition
            "ld_term": float(ld_term),
            "area_term": float(area_term),
            "weighted_sum": float(weighted_sum),
            "weighted_quality": float(weighted_quality),
            "tchebycheff_weight_scale": float(scalarization["tchebycheff_weight_scale"]),
            "tchebycheff_deviation": float(scalarization["tchebycheff_deviation"]),
            "tchebycheff_quality": float(scalarization["tchebycheff_quality"]),
            "scalarized_quality": float(scalarized_quality),
            "base_quality": float(base_quality),
            "unconstrained_design_score": float(unconstrained_design_score),
            "cl_violation_penalty_coefficient": float(self.cl_violation_penalty),
            "area_violation_penalty_coefficient": float(self.area_violation_penalty),
            "cl_violation_penalty": float(cl_penalty),
            "area_violation_penalty": float(area_penalty),
            "constraint_penalty_total": float(constraint_penalty_total),
            "raw_additive_design_score": float(raw_additive_design_score),
            "gate_cl": float(objectives["gate_cl"]),
            "gate_area": float(objectives["gate_area"]),
            "gate_total": float(objectives["gate_total"]),
            "area_gate_min": float(self.area_gate_min),
            "cl_violation_normalized": float(objectives["cl_violation_normalized"]),
            "cl_gate_power": float(self.cl_gate_power),
            "cl_gate_min": float(self.cl_gate_min),
            "design_score_quality": float(design_score_quality),
            "aero_valid": bool(objectives["aero_valid"]),
            "used_invalid_penalty": bool(used_invalid_penalty),
            "invalid_aero_penalty": float(self.invalid_aero_penalty),
            "design_score": float(design_score),
            "initial_design_score": float(getattr(self, "initial_design_score", -np.inf)),
            "best_design_score": float(getattr(self, "best_design_score", -np.inf)),
            "score_improvement": 0.0,
            "no_improve_steps": int(getattr(self, "no_improve_steps", 0)),
            "terminal_best_bonus": 0.0,
            "step_training_reward": float(design_score),
            "reward_unclipped": float(design_score),
            "final_reward": float(design_score),
        }
        return float(design_score), components

    def _is_trackable_for_pareto(self, objectives: Dict) -> bool:
        if not bool(objectives.get("aero_valid", True)):
            return False
        return True if not self.track_only_feasible else bool(objectives.get("is_engineering_feasible", False))

    def _dominates(self, a: Dict, b: Dict) -> bool:
        if self._condition_signature(a) != self._condition_signature(b):
            return False
        if (not np.isfinite(float(a["ld_mean"]))) or (not np.isfinite(float(b["ld_mean"]))):
            return False
        return (
            float(a["ld_mean"]) >= float(b["ld_mean"])
            and float(a["q_area"]) >= float(b["q_area"])
            and (
                float(a["ld_mean"]) > float(b["ld_mean"])
                or float(a["q_area"]) > float(b["q_area"])
            )
        )

    def _is_pareto_improvement(self, objectives: Dict) -> bool:
        if not self._is_trackable_for_pareto(objectives):
            return False
        matching_points = [
            point for point in self.pareto_front if self._condition_signature(point) == self._condition_signature(objectives)
        ]
        if not matching_points:
            return True
        return not any(self._dominates(point, objectives) for point in matching_points)

    def _update_pareto_front(self, candidate: Dict):
        if not self._is_trackable_for_pareto(candidate):
            return
        pool = self.pareto_front + [_to_serializable(candidate.copy())]
        new_front: List[Dict] = []
        for point in pool:
            dominated = any((other is not point) and self._dominates(other, point) for other in pool)
            if not dominated:
                new_front.append(point)
        new_front = self._deduplicate_front(new_front)
        new_front = self._thin_pareto_front(new_front)
        self.pareto_front = self._sort_front(new_front)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._reset_balanced_condition_order()
        options = options or {}
        self.current_step = 0
        self.episode_history = []

        if "condition" in options:
            self.current_condition_index = None
            self._apply_condition(options["condition"])
        elif self.sample_condition_on_reset and self.condition_pool:
            self.sample_condition()
        else:
            self._apply_condition(self.current_condition)

        use_random_start = bool(options.get("random_start", self.random_start))
        if "params" in options and options["params"] is not None:
            params = np.asarray(options["params"], dtype=np.float32)
            self.params = np.clip(params, self.param_low, self.param_high)
        elif use_random_start and self.reset_noise_scale > 0.0:
            rng = getattr(self, "np_random", np.random.default_rng())
            noise = rng.normal(loc=0.0, scale=self.reset_noise_scale, size=self.baseline.shape)
            span = (self.param_high - self.param_low).astype(np.float32)
            self.params = np.clip(self.baseline + noise.astype(np.float32) * span, self.param_low, self.param_high)
        else:
            self.params = self.baseline.copy()

        objectives = self._evaluate_objectives()
        design_score, reward_components = self._calculate_reward(objectives)
        self.initial_design_score = float(design_score)
        self._reset_aero_objectives = {key: objectives.get(key) for key in
                                       ("aero_valid", "aero_metadata", "aero_failure_reason")}
        self.best_design_score = float(design_score)
        self.best_design_objectives = _to_serializable(dict(objectives))
        self.best_design_params = self.params.copy()
        self.no_improve_steps = 0
        reward_components.update(
            {
                "initial_design_score": float(self.initial_design_score),
                "best_design_score": float(self.best_design_score),
                "no_improve_steps": int(self.no_improve_steps),
            }
        )
        obs = self._get_observation(objectives)
        info = {
            "objectives": objectives,
            "reward_components": reward_components,
            "pareto_front_size": len(self.pareto_front),
            "is_pareto_optimal": False,
            "condition": asdict(self.current_condition),
            "condition_vector": self._get_condition_vector().tolist(),
            "condition_index": self.current_condition_index,
            "design_score": float(design_score),
            "best_design_score": float(self.best_design_score),
        }
        return obs, info

    def step(self, action):
        self.current_step += 1
        action = np.asarray(action, dtype=np.float32)
        normalized_action = np.clip(action, self.action_space.low, self.action_space.high)
        physical_delta = normalized_action * self.action_scale_vec
        self.params = np.clip(self.params + physical_delta, self.param_low, self.param_high)
        objectives = self._evaluate_objectives()
        design_score, reward_components = self._calculate_reward(objectives)
        previous_best = float(self.best_design_score)
        if design_score > previous_best + self._eps:
            score_improvement = float(design_score - previous_best)
            self.best_design_score = float(design_score)
            self.best_design_objectives = _to_serializable(dict(objectives))
            self.best_design_params = self.params.copy()
            self.no_improve_steps = 0
        else:
            score_improvement = 0.0
            self.no_improve_steps += 1

        terminated = bool(self.early_stop_patience > 0 and self.no_improve_steps >= self.early_stop_patience)
        truncated = self.current_step >= self.max_steps
        terminal_best_bonus = float(self.best_design_score) if (terminated or truncated) else 0.0
        reward = float(score_improvement + terminal_best_bonus)
        reward_components.update(
            {
                "design_score": float(design_score),
                "previous_best_design_score": float(previous_best),
                "score_improvement": float(score_improvement),
                "best_design_score": float(self.best_design_score),
                "no_improve_steps": int(self.no_improve_steps),
                "terminal_best_bonus": float(terminal_best_bonus),
                "step_training_reward": float(reward),
                "final_reward": float(reward),
            }
        )
        # The next observation must expose the updated best-so-far score B_t.
        # Building it before the update above would return a one-step-stale
        # history feature while the next reward depends on the new B_t.
        obs = self._get_observation(objectives)
        record = {
            "step": int(self.current_step),
            "params": self.params.tolist(),
            "action": normalized_action.tolist(),
            "physical_delta": physical_delta.tolist(),
            "reward": float(reward),
            "design_score": float(design_score),
            "condition": asdict(self.current_condition),
            "objectives": _to_serializable(dict(objectives)),
            "reward_components": _to_serializable(dict(reward_components)),
        }
        self.episode_history.append(record)
        if self.retain_solution_history:
            self.all_evaluated_solutions.append(record)

        was_pareto_improvement = False
        if self.pareto_tracking:
            was_pareto_improvement = self._is_pareto_improvement(objectives)
            pareto_record = _to_serializable(dict(objectives))
            pareto_record["condition"] = asdict(self.current_condition)
            pareto_record["params"] = self.params.tolist()
            pareto_record["step"] = int(self.current_step)
            pareto_record["reward"] = float(design_score)
            self._update_pareto_front(pareto_record)

        info = {
            "objectives": objectives,
            "reward_components": reward_components,
            "pareto_front_size": len(self.pareto_front),
            "is_pareto_optimal": was_pareto_improvement,
            "condition": asdict(self.current_condition),
            "condition_vector": self._get_condition_vector().tolist(),
            "condition_index": self.current_condition_index,
            "design_score": float(design_score),
            "best_design_score": float(self.best_design_score),
        }
        info.update(terminated=terminated, truncated=truncated)
        if self.current_step == 1:
            info["reset_aero_objectives"] = self._reset_aero_objectives
        return obs, reward, terminated, truncated, info

    def get_pareto_front(self) -> List[Dict]:
        return [_to_serializable(dict(item)) for item in self._sort_front(self.pareto_front)]

    def recompute_pareto_front(self) -> List[Dict]:
        if not self.retain_solution_history:
            raise RuntimeError("Recomputing the front requires retain_solution_history=True")
        rebuilt: List[Dict] = []
        for item in self.all_evaluated_solutions:
            point = _to_serializable(dict(item["objectives"]))
            point["condition"] = _to_serializable(item.get("condition", {}))
            point["params"] = _to_serializable(item["params"])
            point["step"] = int(item["step"])
            point["reward"] = float(item.get("design_score", item["reward"]))
            if self._is_trackable_for_pareto(point):
                rebuilt.append(point)

        front: List[Dict] = []
        for point in rebuilt:
            dominated = any((other is not point) and self._dominates(other, point) for other in rebuilt)
            if not dominated:
                front.append(point)

        front = self._deduplicate_front(front)
        front = self._sort_front(front)
        front = self._thin_pareto_front(front)
        self.pareto_front = self._sort_front(front)
        return self.get_pareto_front()

    def save_pareto_front(self, path: str, format: str = "json"):
        front = _to_serializable(self.get_pareto_front())
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if format.lower() == "json":
            with open(path, "w", encoding="utf-8") as f:
                json.dump(front, f, ensure_ascii=False, indent=2)
            return

        if format.lower() == "csv":
            fieldnames = [
                "step",
                "target_cl",
                "ld_weight",
                "area_weight",
                "area_min_ratio",
                "area_max_ratio",
                "ld_mean",
                "ld_design_alpha",
                "ld_multi_alpha_mean",
                "design_alpha",
                "ld_log",
                "ld_norm01",
                "ld_normalized",
                "ld_ratio_to_baseline",
                "ld_relative_improvement",
                "area",
                "area_position",
                "area_center_offset",
                "area_target_ratio",
                "area_half_width_ratio",
                "area_target_error_normalized",
                "area_distance_outside",
                "area_score_raw",
                "area_quality",
                "q_area",
                "cl_cruise",
                "cd_cruise",
                "cl_error_rel",
                "gate_cl",
                "gate_area",
                "gate_total",
                "aero_valid",
                "is_cl_feasible",
                "is_feasible_gate",
                "is_area_feasible",
                "is_engineering_feasible",
                "reward",
                "params",
                "condition_name",
            ]
            with open(path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for item in front:
                    row = {k: item.get(k) for k in fieldnames}
                    if isinstance(row.get("params"), list):
                        row["params"] = json.dumps(_to_serializable(row["params"]), ensure_ascii=False)
                    writer.writerow(_to_serializable(row))
            return

        raise ValueError("format must be 'json' or 'csv'")

    def set_weights(self, ld_ratio: float, area: float):
        self.current_condition = EpisodeCondition(
            target_cl=float(self.current_condition.target_cl),
            ld_ratio=float(ld_ratio),
            area=float(area),
            area_min_ratio=float(self.current_condition.area_min_ratio),
            area_max_ratio=float(self.current_condition.area_max_ratio),
            name=self.current_condition.name,
        )
        self._apply_condition(self.current_condition)

    def render(self):
        pass


class WeightedSumEnv(MultiObjectiveAirfoilEnv):
    pass
