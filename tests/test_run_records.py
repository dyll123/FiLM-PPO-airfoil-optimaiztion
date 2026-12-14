import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts.generate_v9_final_blind_protocol import reference_files, read_condition_csv
from scripts.train_study import commands
from src.aerodynamics.aero_coefficients import AeroSolver
from train_rl import TrainingLoggerCallback, collect_aero_fields, evaluate_policy_once, make_env


def polar(*args, **kwargs):
    return [0.7], [0.01], [70.0], [dict(source="fixture", converged=True, alpha=4.0)]


class RunRecords(unittest.TestCase):
    def test_reference_inputs_recreated_without_old_results(self):
        with tempfile.TemporaryDirectory() as temp:
            inputs = reference_files(Path(temp), 0.7531)
            self.assertEqual(inputs, reference_files(Path(temp), 0.7531))
            self.assertEqual([len(read_condition_csv(p)) for p in inputs], [90, 90])
            inputs[0].write_text("condition_id\nchanged\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                reference_files(Path(temp), 0.7531)

    def test_train_command_layout(self):
        jobs = list(commands("conditioning", [0, 1, 2]))
        self.assertEqual(9, len(jobs))
        for cmd in jobs:
            method = cmd[cmd.index("--policy-architecture") + 1]
            self.assertEqual(cmd[cmd.index("--models-root") + 1], f"models/conditioning/{method}")

    def test_missing_flag_is_not_nonconvergence(self):
        self.assertIsNone(collect_aero_fields({})["aero_converged"])
        self.assertIs(collect_aero_fields({"aero_metadata": [{"converged": False}]})["aero_converged"], False)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=polar)
    def test_reset_only_budget(self, mock):
        env, model = make_env(), Mock()
        with self.assertRaises(ValueError):
            evaluate_policy_once(model, env, max_aero_calls=0)
        result = evaluate_policy_once(model, env, max_aero_calls=1)
        self.assertIs(result["reset_aero"]["aero_converged"], True)
        self.assertEqual(result["termination_reason"], "budget_boundary")
        self.assertEqual(result["trajectory"], [])
        model.predict.assert_not_called()
        self.assertEqual(mock.call_count, 2)  # environment construction and reset

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=polar)
    def test_natural_stop_at_budget_is_complete(self, mock):
        env, model = make_env(training=True), Mock()
        model.predict.return_value = (np.zeros(env.action_space.shape), None)
        result = evaluate_policy_once(model, env, max_aero_calls=9)
        self.assertTrue(result["prefix_complete"])
        self.assertEqual(result["termination_reason"], "no_improvement")
        self.assertEqual(len(result["trajectory"]), 8)
        self.assertEqual(len(env.all_evaluated_solutions), 0)
        self.assertEqual(mock.call_count, 10)
        env.max_steps = 8
        result = evaluate_policy_once(model, env)
        self.assertEqual(result["termination_reason"], "no_improvement_and_step_limit")

    def test_callback_keeps_reset_and_failure_separate(self):
        logger = TrainingLoggerCallback(None, None, eval_freq=0)
        logger.locals = {"infos": [{
            "episode": {"r": 0.0, "l": 1}, "condition": {"name": "example"},
            "reset_aero_objectives": {"aero_valid": True, "aero_metadata": [{"converged": True}]},
            "objectives": {"aero_valid": False, "aero_failure_reason": "missing polar"},
            "terminated": False, "truncated": True,
        }]}
        self.assertTrue(logger._on_step())
        audit = logger.episode_audit[0]
        self.assertEqual(audit["termination_reason"], "step_limit")
        self.assertEqual(audit["converged"], [True, None])
        self.assertEqual(audit["failure_reasons"], {"1": "missing polar"})

    @patch.object(AeroSolver, "_check_su2", return_value=False)
    @patch("src.aerodynamics.xfoil_interface.XFOILAnalyzer")
    def test_reuse_analyzer_without_caching_solutions(self, analyzer, _su2):
        analyze = analyzer.return_value.analyze_coords
        analyze.return_value = {"Cl": 0.7, "Cd": 0.01, "L/D": 70.0}
        solver = AeroSolver()
        for _ in range(3):
            solver.analyze_coords(np.zeros((20, 2)))
        analyzer.assert_called_once()
        self.assertEqual(analyze.call_count, 3)
