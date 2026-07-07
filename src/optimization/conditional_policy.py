from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class FiLMLayer(nn.Module):
    """Simple FiLM block: x -> (1 + gamma(c)) * h(x) + beta(c)."""

    def __init__(self, hidden_dim: int, condition_dim: int):
        super().__init__()
        self.feature_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.affine = nn.Linear(condition_dim, 2 * hidden_dim)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, x: torch.Tensor, condition_embedding: torch.Tensor) -> torch.Tensor:
        h = self.feature_block(x)
        gamma, beta = self.affine(condition_embedding).chunk(2, dim=-1)
        return h * (1.0 + gamma) + beta


class ConditionalFiLMExtractor(BaseFeaturesExtractor):
    """
    State branch + condition branch feature extractor for SB3 PPO.

    The flat observation is assumed to be:
        [state_features | condition_features]
    where the condition block is produced by MultiObjectiveAirfoilEnv.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        state_dim: int,
        condition_dim: int,
        features_dim: int = 128,
        hidden_dim: int = 128,
    ):
        super().__init__(observation_space, features_dim)

        total_dim = int(np.prod(observation_space.shape))
        if state_dim + condition_dim != total_dim:
            raise ValueError(
                f"Observation split mismatch: state_dim({state_dim}) + condition_dim({condition_dim}) != total_dim({total_dim})"
            )
        if condition_dim <= 0:
            raise ValueError("ConditionalFiLMExtractor requires condition_dim > 0")

        self.state_dim = int(state_dim)
        self.condition_dim = int(condition_dim)

        self.state_encoder = nn.Sequential(
            nn.Linear(self.state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.condition_encoder = nn.Sequential(
            nn.Linear(self.condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.film_1 = FiLMLayer(hidden_dim=hidden_dim, condition_dim=hidden_dim)
        self.film_2 = FiLMLayer(hidden_dim=hidden_dim, condition_dim=hidden_dim)
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, features_dim),
            nn.LayerNorm(features_dim),
            nn.SiLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        obs = observations.float()
        state = obs[..., : self.state_dim]
        condition = obs[..., self.state_dim : self.state_dim + self.condition_dim]

        x = self.state_encoder(state)
        c = self.condition_encoder(condition)
        x = self.film_1(x, c)
        x = torch.nn.functional.silu(x)
        x = self.film_2(x, c)
        x = torch.nn.functional.silu(x)
        return self.output_layer(x)


def build_film_policy_kwargs(
    env,
    features_dim: int = 128,
    hidden_dim: int = 128,
    pi_vf_hidden: Sequence[int] = (128, 128),
) -> Dict:
    """Helper to build SB3 PPO policy_kwargs for the conditional FiLM extractor."""

    if not hasattr(env, "state_obs_dim") or not hasattr(env, "condition_dim"):
        raise AttributeError("env must expose state_obs_dim and condition_dim for FiLM conditioning")
    if int(env.condition_dim) <= 0:
        raise ValueError("env.condition_dim must be > 0 to use FiLM")

    return {
        "features_extractor_class": ConditionalFiLMExtractor,
        "features_extractor_kwargs": {
            "state_dim": int(env.state_obs_dim),
            "condition_dim": int(env.condition_dim),
            "features_dim": int(features_dim),
            "hidden_dim": int(hidden_dim),
        },
        "net_arch": {
            "pi": list(pi_vf_hidden),
            "vf": list(pi_vf_hidden),
        },
    }


def build_concat_policy_kwargs(pi_vf_hidden: Sequence[int] = (128, 128)) -> Dict:
    """
    Build SB3 PPO policy_kwargs for the concatenation baseline.

    This uses SB3's default flat observation processing, so the condition vector
    is injected only by appending it to the state observation.
    """

    return {
        "net_arch": {
            "pi": list(pi_vf_hidden),
            "vf": list(pi_vf_hidden),
        },
    }

