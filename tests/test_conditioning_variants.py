"""Offline checks for the policy variants using only synthetic observations."""
import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

from src.optimization.conditional_policy import (
    POLICY_MODEL_NAMES,
    BetaOnlyExtractor,
    ConditionalFiLMExtractor,
    MatchedConcatExtractor,
    initialize_neutral_film,
)
from train_rl import build_training_policy


class SpacesOnly(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-10, 10, (22,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (14,), dtype=np.float32)

    def reset(self, *args, **kwargs):
        raise AssertionError("The policy test must not reset the environment")

    def step(self, action):
        raise AssertionError("The policy test must not evaluate an action")


class ConditioningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def make(self, variant, seed=0):
        model, _ = build_training_policy(
            variant, SpacesOnly(), SimpleNamespace(state_obs_dim=19, condition_dim=3),
            seed=seed, verbose=0, tensorboard_log=None,
        )
        self.addCleanup(model.get_env().close)
        return model

    def test_policy_shapes_and_parameter_matching(self):
        self.assertEqual(len(set(POLICY_MODEL_NAMES.values())), 4)
        for name, kind, total in (
            ("film", ConditionalFiLMExtractor, 204189),
            ("neutral-film", ConditionalFiLMExtractor, 204189),
            ("beta-only", BetaOnlyExtractor, 204189),
            ("concat-matched", MatchedConcatExtractor, 204349),
        ):
            with self.subTest(variant=name):
                model = self.make(name)
                extractor = model.policy.features_extractor
                self.assertIs(type(extractor), kind)
                self.assertEqual(sum(p.numel() for p in model.policy.parameters()), total)
                sample = torch.zeros(4, 22, device=model.device)
                self.assertEqual(extractor(sample).shape, (4, 128))
                if name == "beta-only":
                    self.assertEqual(extractor.inactive_gamma_parameters, 33024)

    def test_neutral_initialization_changes_only_gamma_after_sb3_setup(self):
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                full = self.make("film", seed)
                before = full.policy.state_dict()
                rng = torch.get_rng_state()
                neutral = self.make("neutral-film", seed)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                actual = neutral.policy.state_dict()
                self.assertEqual(before.keys(), actual.keys())
                for name, tensor in actual.items():
                    expected = before[name]
                    if name.endswith(("film_1.affine.weight", "film_2.affine.weight",
                                      "film_1.affine.bias", "film_2.affine.bias")):
                        if name.endswith(".weight"):
                            self.assertGreater(expected[:128].count_nonzero().item(), 0)
                        self.assertEqual(tensor[:128].count_nonzero().item(), 0)
                        tensor, expected = tensor[128:], expected[128:]
                    self.assertTrue(torch.equal(tensor, expected), name)

    def test_only_neutral_scale_can_learn(self):
        neutral = self.make("neutral-film").policy.features_extractor
        shift = self.make("beta-only").policy.features_extractor
        device = next(neutral.parameters()).device
        observations = torch.linspace(-0.9, 0.9, 12 * 22, device=device).reshape(12, 22)
        a, b = neutral(observations), shift(observations)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
        for output, extractor in ((a, neutral), (b, shift)):
            probe = torch.linspace(-1, 1, output.numel(), device=device).reshape_as(output)
            (output * probe).sum().backward()
            for block in (extractor.film_1, extractor.film_2):
                for param in (block.affine.weight, block.affine.bias):
                    gamma, beta = param.grad.chunk(2)
                    self.assertEqual(bool(gamma.count_nonzero()), extractor is neutral)
                    self.assertGreater(beta.count_nonzero().item(), 0)

    def test_neutral_initialization_rejects_updated_or_shift_only_models(self):
        with self.assertRaises(ValueError):
            initialize_neutral_film(self.make("beta-only"))
        trained = self.make("film")
        trained.num_timesteps = 1
        with self.assertRaises(ValueError):
            initialize_neutral_film(trained)


if __name__ == "__main__":
    unittest.main()
