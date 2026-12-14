"""Offline checks for the matched-policy experiment. No solver or training required."""

import csv
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import evaluate_conditioning as trial


def fake_aero(*args, **kwargs):
    return [0.75], [0.01], [75.0], [{"source": "mock", "converged": True}]


def constant_model(path, device):
    method = path.parents[2].name
    return SimpleNamespace(
        seed=int(path.parents[1].name[-1]), num_timesteps=trial.STEP,
        policy=SimpleNamespace(features_extractor=object.__new__(trial.METHODS[method])),
        observation_space=SimpleNamespace(shape=(22,)), action_space=SimpleNamespace(shape=(14,)),
        set_random_seed=lambda seed: None,
        predict=lambda obs, deterministic: (np.zeros(14, dtype=np.float32), None),
    )


def read_table(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


class ConditioningEvaluationTests(unittest.TestCase):
    def test_registered_pools_and_matched_seeds(self):
        pools = trial.read_pools()
        self.assertEqual((len(pools), sum(len(rows) for _, rows in pools)), (9, 45))
        self.assertEqual(trial.BUDGET, 500)
        self.assertEqual(trial.REPORT_WEIGHTS, (0.18, 0.34, 0.49, 0.66, 0.82))
        for method in trial.METHODS:
            first = trial.identity(method, 2, "fn500_interp_01", 0)
            self.assertEqual(first["rollout_seed"], 20260831 + 78 * 1_000_000 + 2)
            later = trial.identity(method, 1, "fn500_joint_03", 6)
            self.assertEqual(later["rollout_seed"], 20260831 + 86 * 1_000_000 + 10_000 + 100 + 1)
            self.assertEqual(later["source_ld_weight"], 0.3)
        with self.assertRaises(RuntimeError):
            trial.identity("beta-only", 0, "fn500_interp_01", 120)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords")
    def test_reset_only_failure_and_natural_completion_at_boundary(self, solver):
        group, members = trial.read_pools()[0]
        solver.side_effect = fake_aero
        env = trial.v9.make_env(**trial.ENV_OPTIONS)
        self.addCleanup(env.close)
        path = trial.checkpoint_path(Path("models"), "neutral-film", 0)
        model = constant_model(path, "cpu")
        meta = trial.identity("neutral-film", 0, group, 0)
        row = trial.propose(model, env, path, members[0], meta, 1)
        self.assertEqual((row["rollout_steps"], row["prefix_complete"]), (0, False))
        self.assertEqual(row["termination_reason"], "budget_boundary")
        self.assertTrue(row["reset_aero"]["aero_converged"])
        solver.side_effect = [fake_aero(), ValueError("mock missing polar")]
        row = trial.propose(model, env, path, members[0], meta, 2)
        self.assertEqual((row["rollout_steps"], row["invalid_aero_steps"]), (1, 1))
        self.assertFalse(row["prefix_complete"])
        calls = list(trial.call_rows([row]))
        self.assertEqual([r["call_role"] for r in calls], ["reset", "action"])
        self.assertIsNone(calls[-1]["aero_converged"])
        self.assertEqual(calls[-1]["aero_failure_reason"], "ValueError: mock missing polar")
        solver.side_effect = fake_aero
        row = trial.propose(model, env, path, members[0], meta, 9)
        self.assertTrue(row["prefix_complete"])
        self.assertTrue(row["terminated"])
        self.assertFalse(row["deterministic"])
        self.assertEqual((row["rollout_steps"], row["aero_solver_calls"]), (8, 9))
        self.assertEqual(env.max_steps, 40)
        self.assertEqual(solver.call_count, 1 + 1 + 2 + 9)

    @patch("src.optimization.multi_objective_env.aero_score_multi_coords", side_effect=fake_aero)
    @patch.object(trial, "get_solver", return_value=SimpleNamespace(
        preferred="xfoil", solvers={"xfoil": True}, allow_surrogate=False,
    ))
    @patch.object(trial, "load_ppo_checkpoint", side_effect=constant_model)
    @patch.object(trial, "BUDGET", 11)
    def test_all_arms_shared_selection_and_resume(self, loader, solver, aero):
        with TemporaryDirectory(dir=Path(__file__).parent) as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            for method in trial.METHODS:
                for seed in trial.SEEDS:
                    path = trial.checkpoint_path(root, method, seed)
                    path.parent.mkdir(parents=True)
                    path.write_bytes(b"mock checkpoint")
            argv = ["evaluate_conditioning", "--models-root", temp, "--results-root", temp]
            with patch.object(sys, "argv", argv):
                trial.main()
                with self.assertRaises(SystemExit):
                    trial.main()
            out = root / "conditioning_500"
            pools = read_table(out / "pool_summary.csv")
            self.assertEqual(len(pools), 81)
            self.assertTrue(all(r["total_candidate_calls"] == "11" and r["excluded_boundary_calls"] == "2"
                                and r["completed_rollouts"] == "1" for r in pools))
            selected = read_table(out / "selected_outputs.csv")
            self.assertEqual(len(selected), 405)
            self.assertTrue(all("_proposal0.10_" in r["candidate_id"] for r in selected))
            self.assertEqual(len(read_table(out / "paired_by_seed.csv")), 12)
            self.assertEqual(aero.call_count, 81 * 11 + 9)
            self.assertEqual(sum(len(read_table(p)) for p in out.rglob("xfoil_evaluations.csv")), 81 * 11)
            with patch.object(sys, "argv", argv + ["--resume"]):
                trial.main()
                self.assertEqual(loader.call_count, 9)
                self.assertEqual(aero.call_count, 81 * 11 + 9)
                path.write_bytes(b"different mock checkpoint")
                with self.assertRaises(SystemExit):
                    trial.main()

    def test_corrupt_progress_is_rejected(self):
        group = "fn500_single_01"
        row = dict(trial.identity("beta-only", 0, group, 0), trajectory=[],
                   prefix_complete=False, aero_solver_calls=1)
        with patch.object(trial.v9, "read_jsonl", return_value=[row]):
            with self.assertRaises(ValueError):
                trial.read_progress(Path("unused"), "beta-only", 0)


if __name__ == "__main__":
    unittest.main()
