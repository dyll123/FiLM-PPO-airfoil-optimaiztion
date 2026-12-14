import unittest
from unittest.mock import patch

import numpy as np
import torch
from gymnasium import spaces

from src.aerodynamics.aero_coefficients import AeroSolver
from src.optimization.conditional_policy import (
    ConditionalFiLMExtractor,
    MatchedConcatExtractor,
    build_film_policy_kwargs,
    build_matched_concat_policy_kwargs,
)
from src.optimization.multi_objective_env import (
    EpisodeCondition,
    MultiObjectiveAirfoilEnv,
    quality_scalarization_components,
)
from src.optimization.selection import constrained_ld_selection_components
from scripts.evaluate_v3_target_area_grid import _cross_weight_score
from train_rl import build_default_condition_pool, build_ppo_model, linear_learning_rate_schedule


def fake_aero(_coords, alphas=None, reynolds=1.0e6, mach=0.0, return_metadata=False):
    alphas = list(alphas or [4.0])
    cls = [0.6 for _ in alphas]
    cds = [0.01 for _ in alphas]
    lds = [60.0 for _ in alphas]
    metadata = [
        {
            "alpha": float(alpha),
            "source": "mock-xfoil",
            "converged": True,
            "reynolds": float(reynolds),
            "mach": float(mach),
        }
        for alpha in alphas
    ]
    return (cls, cds, lds, metadata) if return_metadata else (cls, cds, lds)


class ReviewerRevisionTests(unittest.TestCase):
    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_objective_is_single_point_four_degrees(self, _mock):
        env = MultiObjectiveAirfoilEnv()
        self.assertEqual(env.cruise_alphas.tolist(), [4.0])
        self.assertEqual(env.design_alpha_index, 0)
        objectives = env._evaluate_params(env.baseline)
        self.assertEqual(objectives["design_alpha"], 4.0)
        self.assertEqual(objectives["ld_at_design_alpha"], objectives["ld_mean"])
        self.assertEqual(objectives["aero_solver_call_count"], 2)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_observation_contains_history_best(self, _mock):
        env = MultiObjectiveAirfoilEnv()
        obs, _ = env.reset()
        self.assertEqual(obs.shape, env.observation_space.shape)
        best_index = 2 * env.n_weights + 4
        expected = env.best_design_score / env.reward_high
        self.assertAlmostEqual(float(obs[best_index]), float(expected), places=6)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_step_observation_contains_updated_history_best(self, _mock):
        env = MultiObjectiveAirfoilEnv()
        env.reset()
        previous_best = float(env.best_design_score)
        improved_score = previous_best + 5.0

        with patch.object(env, "_calculate_reward", return_value=(improved_score, {})):
            obs, _, _, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))

        best_index = 2 * env.n_weights + 4
        expected = np.clip(improved_score / env.reward_high, -10.0, 10.0)
        self.assertAlmostEqual(float(info["best_design_score"]), improved_score, places=6)
        self.assertAlmostEqual(float(obs[best_index]), float(expected), places=6)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_cl_gate_uses_tolerance_normalized_strict_violation(self, _mock):
        env = MultiObjectiveAirfoilEnv(gamma_cl=1.0, cl_gate_min=0.05)
        gate_at_tolerance, _, normalized_at_tolerance = env._cl_gate_from_error(0.02)
        gate_at_four_percent, _, normalized_at_four_percent = env._cl_gate_from_error(0.04)

        self.assertAlmostEqual(gate_at_tolerance, 1.0, places=7)
        self.assertAlmostEqual(normalized_at_tolerance, 0.0, places=7)
        self.assertAlmostEqual(normalized_at_four_percent, 1.0, places=7)
        self.assertAlmostEqual(gate_at_four_percent, 0.05 + 0.95 * np.exp(-1.0), places=7)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_v6a_linear_exponential_cl_gate_is_boundary_sensitive(self, _mock):
        quadratic_env = MultiObjectiveAirfoilEnv(
            gamma_cl=1.0,
            cl_gate_power=2.0,
            cl_gate_min=0.05,
        )
        linear_env = MultiObjectiveAirfoilEnv(
            gamma_cl=1.0,
            cl_gate_power=1.0,
            cl_gate_min=0.05,
        )
        marginal_error = 0.021675
        quadratic_gate, _, normalized_violation = quadratic_env._cl_gate_from_error(marginal_error)
        linear_gate, _, linear_normalized_violation = linear_env._cl_gate_from_error(marginal_error)

        expected_violation = (marginal_error - 0.02) / 0.02
        self.assertAlmostEqual(normalized_violation, expected_violation, places=12)
        self.assertAlmostEqual(linear_normalized_violation, expected_violation, places=12)
        self.assertAlmostEqual(
            quadratic_gate,
            0.05 + 0.95 * np.exp(-(expected_violation**2)),
            places=12,
        )
        self.assertAlmostEqual(
            linear_gate,
            0.05 + 0.95 * np.exp(-expected_violation),
            places=12,
        )
        self.assertLess(linear_gate, quadratic_gate)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_cl_gate_power_must_be_positive(self, _mock):
        with self.assertRaisesRegex(ValueError, "cl_gate_power"):
            MultiObjectiveAirfoilEnv(cl_gate_power=0.0)

    def test_condition_residual_is_optional_zero_initialized_and_shape_preserving(self):
        observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(10,),
            dtype=np.float32,
        )
        legacy = ConditionalFiLMExtractor(
            observation_space,
            state_dim=7,
            condition_dim=3,
            features_dim=8,
            hidden_dim=16,
        )
        residual = ConditionalFiLMExtractor(
            observation_space,
            state_dim=7,
            condition_dim=3,
            features_dim=8,
            hidden_dim=16,
            condition_residual=True,
        )

        self.assertFalse(legacy.condition_residual)
        self.assertFalse(hasattr(legacy, "condition_residual_projection"))
        self.assertTrue(residual.condition_residual)
        self.assertTrue(hasattr(residual, "condition_residual_projection"))
        self.assertEqual(torch.count_nonzero(residual.condition_residual_projection.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(residual.condition_residual_projection.bias).item(), 0)
        legacy_parameter_count = sum(param.numel() for param in legacy.parameters())
        residual_parameter_count = sum(param.numel() for param in residual.parameters())
        self.assertEqual(residual_parameter_count - legacy_parameter_count, 16 * 8 + 8)

        observations = torch.zeros((4, 10), dtype=torch.float32)
        self.assertEqual(tuple(legacy(observations).shape), (4, 8))
        self.assertEqual(tuple(residual(observations).shape), (4, 8))

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_matched_concat_parameter_budget(self, _mock):
        env = MultiObjectiveAirfoilEnv()
        extractor = MatchedConcatExtractor(
            env.observation_space,
            features_dim=128,
            hidden_dim=224,
            hidden_layers=3,
        )
        extractor_parameters = sum(param.numel() for param in extractor.parameters())
        self.assertEqual(extractor_parameters, 136_352)
        observations = torch.zeros((4, env.observation_space.shape[0]), dtype=torch.float32)
        self.assertEqual(tuple(extractor(observations).shape), (4, 128))

        model = build_ppo_model(
            env,
            build_matched_concat_policy_kwargs(),
            verbose=0,
            seed=0,
        )
        policy_parameters = sum(param.numel() for param in model.policy.parameters())
        self.assertEqual(policy_parameters, 204_349)
        self.assertLess(abs(policy_parameters - 204_189) / 204_189, 0.001)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_film_policy_kwargs_record_condition_residual_switch(self, _mock):
        env = MultiObjectiveAirfoilEnv()
        legacy_kwargs = build_film_policy_kwargs(env)
        residual_kwargs = build_film_policy_kwargs(env, condition_residual=True)

        self.assertFalse(legacy_kwargs["features_extractor_kwargs"]["condition_residual"])
        self.assertTrue(residual_kwargs["features_extractor_kwargs"]["condition_residual"])

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_ld_and_area_reward_qualities_are_bounded_and_equally_scaled(self, _mock):
        env = MultiObjectiveAirfoilEnv()
        self.assertEqual(env._area_quality_from_score(25.0), 0.0)
        self.assertEqual(env._area_quality_from_score(30.0), 0.0)
        self.assertAlmostEqual(env._area_quality_from_score(40.0), 0.5, places=7)
        self.assertEqual(env._area_quality_from_score(50.0), 1.0)

        _, reset_info = env.reset()
        components = reset_info["reward_components"]
        self.assertGreaterEqual(components["ld_quality"], 0.0)
        self.assertLessEqual(components["ld_quality"], 1.0)
        self.assertGreaterEqual(components["area_quality"], 0.0)
        self.assertLessEqual(components["area_quality"], 1.0)
        floor = env.design_score_quality_floor
        expected_score = env.reward_high * components["gate_total"] * (
            floor + (1.0 - floor) * components["weighted_quality"]
        )
        self.assertAlmostEqual(reset_info["design_score"], expected_score, places=7)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_v4_quality_floor_amplifies_preference_term_without_changing_range(self, _mock):
        env = MultiObjectiveAirfoilEnv(design_score_quality_floor=0.10)
        _, reset_info = env.reset()
        components = reset_info["reward_components"]
        expected_score = env.reward_high * components["gate_total"] * (
            0.10 + 0.90 * components["weighted_quality"]
        )
        self.assertAlmostEqual(reset_info["design_score"], expected_score, places=7)
        self.assertEqual(components["design_score_quality_floor"], 0.10)
        self.assertGreaterEqual(reset_info["design_score"], env.invalid_aero_penalty)
        self.assertLessEqual(reset_info["design_score"], env.reward_high)

    def test_normalized_tchebycheff_scalarization_matches_declared_formula(self):
        components = quality_scalarization_components(
            ld_quality=0.80,
            area_quality=0.40,
            ld_weight=0.70,
            area_weight=0.30,
            reward_mode="tchebycheff",
        )
        expected_deviation = max(0.70 * 0.20, 0.30 * 0.60) / 0.70
        self.assertAlmostEqual(components["tchebycheff_deviation"], expected_deviation, places=12)
        self.assertAlmostEqual(components["tchebycheff_quality"], 1.0 - expected_deviation, places=12)
        self.assertEqual(components["scalarized_quality"], components["tchebycheff_quality"])
        self.assertGreaterEqual(components["scalarized_quality"], 0.0)
        self.assertLessEqual(components["scalarized_quality"], 1.0)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_v5_design_score_uses_tchebycheff_quality_and_restored_floor(self, _mock):
        env = MultiObjectiveAirfoilEnv(
            reward_mode="tchebycheff",
            design_score_quality_floor=0.50,
        )
        _, reset_info = env.reset()
        components = reset_info["reward_components"]
        expected_score = env.reward_high * components["gate_total"] * (
            0.50 + 0.50 * components["tchebycheff_quality"]
        )
        self.assertEqual(components["reward_mode"], "tchebycheff")
        self.assertEqual(components["reward_stage"], "normalized_tchebycheff_quality")
        self.assertAlmostEqual(components["scalarized_quality"], components["tchebycheff_quality"], places=12)
        self.assertAlmostEqual(reset_info["design_score"], expected_score, places=7)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_v7_additive_constraints_preserve_quality_and_subtract_normalized_violations(self, _mock):
        env = MultiObjectiveAirfoilEnv(
            reward_mode="tchebycheff",
            design_score_quality_floor=0.50,
            constraint_combination="additive",
            cl_violation_penalty=25.0,
            area_violation_penalty=25.0,
        )
        _, initial = env.reset()
        objectives = initial["objectives"].copy()
        objectives["aero_valid"] = True
        objectives["cl_violation_normalized"] = 0.50
        objectives["area_distance_outside"] = 0.25

        score, components = env._calculate_reward(objectives)
        expected_unconstrained = 50.0 * (
            0.50 + 0.50 * components["tchebycheff_quality"]
        )
        expected_penalty = 25.0 * 0.50 + 25.0 * 0.25

        self.assertEqual(components["constraint_combination"], "additive")
        self.assertAlmostEqual(components["unconstrained_design_score"], expected_unconstrained, places=12)
        self.assertAlmostEqual(components["cl_violation_penalty"], 12.50, places=12)
        self.assertAlmostEqual(components["area_violation_penalty"], 6.25, places=12)
        self.assertAlmostEqual(components["constraint_penalty_total"], expected_penalty, places=12)
        self.assertAlmostEqual(score, expected_unconstrained - expected_penalty, places=12)

    def test_v7_cross_weight_rescoring_matches_additive_environment_formula(self):
        candidate = {
            "gate_total": 0.01,
            "ld_quality": 0.80,
            "area_quality": 0.40,
            "cl_error_rel": 0.03,
            "area_target_error_normalized": 1.25,
        }
        scalarization = quality_scalarization_components(
            ld_quality=0.80,
            area_quality=0.40,
            ld_weight=0.70,
            area_weight=0.30,
            reward_mode="tchebycheff",
        )
        expected = (
            50.0 * (0.50 + 0.50 * scalarization["scalarized_quality"])
            - 25.0 * 0.50
            - 25.0 * 0.25
        )
        actual = _cross_weight_score(
            candidate,
            ld_weight=0.70,
            quality_floor=0.50,
            reward_mode="tchebycheff",
            constraint_combination="additive",
            cl_violation_penalty=25.0,
            area_violation_penalty=25.0,
        )
        self.assertAlmostEqual(actual, expected, places=12)

    def test_linear_learning_rate_schedule_hits_declared_endpoints(self):
        schedule = linear_learning_rate_schedule(1.0e-4, 1.0e-5)
        self.assertAlmostEqual(schedule(1.0), 1.0e-4, places=12)
        self.assertAlmostEqual(schedule(0.5), 5.5e-5, places=12)
        self.assertAlmostEqual(schedule(0.0), 1.0e-5, places=12)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_training_condition_support_maps_to_minus_one_plus_one(self, _mock):
        env = MultiObjectiveAirfoilEnv()
        env.set_condition(
            EpisodeCondition(
                target_cl=0.96 * env.baseline_cl,
                ld_ratio=0.10,
                area=0.90,
                area_min_ratio=1.00,
                area_max_ratio=1.02,
            )
        )
        np.testing.assert_allclose(env._get_condition_vector(), [-1.0, -1.0, -1.0], atol=1e-6)
        env.set_condition(
            EpisodeCondition(
                target_cl=1.04 * env.baseline_cl,
                ld_ratio=0.90,
                area=0.10,
                area_min_ratio=1.02,
                area_max_ratio=1.04,
            )
        )
        np.testing.assert_allclose(env._get_condition_vector(), [1.0, 1.0, 1.0], atol=1e-6)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_area_quality_tracks_interval_midpoint_and_has_independent_gate(self, _mock):
        env = MultiObjectiveAirfoilEnv(
            area_min_ratio=1.01,
            area_max_ratio=1.03,
            area_score_scale=1.00,
            area_gate_min=0.05,
        )
        at_target = env._target_area_components(env.area_center)
        at_lower_bound = env._target_area_components(env.area_min)
        outside_by_one_half_width = env._target_area_components(env.area_min - 0.5 * env.area_interval)

        self.assertTrue(at_target["area_feasible"])
        self.assertEqual(at_target["gate_area"], 1.0)
        self.assertEqual(at_target["q_area"], 50.0)
        self.assertEqual(at_target["area_quality"], 1.0)

        self.assertTrue(at_lower_bound["area_feasible"])
        self.assertEqual(at_lower_bound["gate_area"], 1.0)
        self.assertAlmostEqual(at_lower_bound["q_area"], 30.0, places=7)
        self.assertEqual(at_lower_bound["area_quality"], 0.0)

        self.assertFalse(outside_by_one_half_width["area_feasible"])
        self.assertAlmostEqual(outside_by_one_half_width["area_distance_outside"], 1.0, places=7)
        expected_gate = 0.05 + 0.95 * np.exp(-1.0)
        self.assertAlmostEqual(outside_by_one_half_width["gate_area"], expected_gate, places=7)
        self.assertAlmostEqual(
            outside_by_one_half_width["q_area"],
            env.area_reward_outside_max * expected_gate,
            places=7,
        )

    def test_default_training_pool_is_dense_135_condition_grid(self):
        pool = build_default_condition_pool(0.7531)
        self.assertEqual(len(pool), 135)
        self.assertEqual(len({round(cond.target_cl / 0.7531, 8) for cond in pool}), 9)
        self.assertEqual(len({round(cond.ld_ratio, 8) for cond in pool}), 5)
        self.assertEqual(len({(round(cond.area_min_ratio, 8), round(cond.area_max_ratio, 8)) for cond in pool}), 3)
        self.assertEqual({round(cond.ld_ratio, 2) for cond in pool}, {0.10, 0.30, 0.50, 0.70, 0.90})
        self.assertEqual(
            {round(0.5 * (cond.area_min_ratio + cond.area_max_ratio), 2) for cond in pool},
            {1.01, 1.02, 1.03},
        )

    def test_postprocessing_preserves_weighted_design_score(self):
        common = {
            "is_feasible_gate": True,
            "is_area_feasible": True,
            "is_engineering_feasible": True,
            "cl_error_rel": 0.0,
            "q_area": 45.0,
            "gate_cl": 1.0,
            "gate_area": 1.0,
        }
        high_weighted_score = constrained_ld_selection_components(
            {**common, "reward": 48.0, "ld_mean": 70.0}
        )
        high_ld_only = constrained_ld_selection_components(
            {**common, "reward": 44.0, "ld_mean": 90.0}
        )
        self.assertGreater(
            high_weighted_score["selection_score"],
            high_ld_only["selection_score"],
        )
        self.assertEqual(
            high_weighted_score["selection_metric"],
            "engineering_feasible_then_weighted_score",
        )

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    def test_balanced_condition_sampling_visits_each_condition_once_per_cycle(self, _mock):
        conditions = [
            EpisodeCondition(target_cl=0.58, name="low"),
            EpisodeCondition(target_cl=0.60, name="center"),
            EpisodeCondition(target_cl=0.62, name="high"),
        ]
        env = MultiObjectiveAirfoilEnv(
            condition_pool=conditions,
            sample_condition_on_reset=True,
            balanced_condition_sampling=True,
        )
        first_cycle = []
        second_cycle = []
        for index in range(6):
            _, info = env.reset(seed=123 if index == 0 else None)
            (first_cycle if index < 3 else second_cycle).append(info["condition_index"])

        self.assertEqual(set(first_cycle), {0, 1, 2})
        self.assertEqual(set(second_cycle), {0, 1, 2})
        self.assertEqual(env.condition_sample_counts.tolist(), [2, 2, 2])

    @patch("src.aerodynamics.xfoil_interface.XFOILAnalyzer._check_available", return_value=False)
    @patch.object(AeroSolver, "_check_su2", return_value=False)
    def test_required_xfoil_does_not_silently_fallback(self, _su2, _xfoil):
        solver = AeroSolver(preferred_solver="xfoil", allow_surrogate=False)
        solver.solvers["xfoil"] = False
        with self.assertRaises(RuntimeError):
            solver._select_solver()


if __name__ == "__main__":
    unittest.main()
