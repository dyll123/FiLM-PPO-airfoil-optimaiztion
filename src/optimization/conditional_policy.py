from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


POLICY_MODEL_NAMES = {
    "film": "ppo_airfoil_conditional_film",
    "neutral-film": "ppo_airfoil_film_neutral",
    "beta-only": "ppo_airfoil_beta_only",
    "concat-matched": "ppo_airfoil_conditional_concat_matched",
}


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
        condition_residual: bool = False,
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
        self.condition_residual = bool(condition_residual)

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
        if self.condition_residual:
            self.condition_residual_projection = nn.Linear(hidden_dim, features_dim)
            nn.init.zeros_(self.condition_residual_projection.weight)
            nn.init.zeros_(self.condition_residual_projection.bias)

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
        features = self.output_layer(x)
        if self.condition_residual:
            features = features + self.condition_residual_projection(c)
        return features


class OffsetBlock(nn.Module):
    """Add the learned conditional offset while holding the scale at one."""

    def __init__(self, block: FiLMLayer):
        super().__init__()
        # Preserve the full affine allocation and seeded SB3 initialization.
        # Only the beta rows participate in the forward and backward passes.
        self.feature_block = block.feature_block
        self.affine = block.affine

    def forward(self, x: torch.Tensor, condition_embedding: torch.Tensor) -> torch.Tensor:
        start = self.affine.out_features // 2
        beta = nn.functional.linear(
            condition_embedding, self.affine.weight[start:], self.affine.bias[start:]
        )
        return self.feature_block(x) + beta


class BetaOnlyExtractor(ConditionalFiLMExtractor):
    """Two additive conditioning blocks with the original FiLM parameter layout."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.film_1 = OffsetBlock(self.film_1)
        self.film_2 = OffsetBlock(self.film_2)

    @property
    def inactive_gamma_parameters(self) -> int:
        return sum(
            (block.affine.weight.numel() + block.affine.bias.numel()) // 2
            for block in (self.film_1, self.film_2)
        )


@torch.no_grad()
def initialize_neutral_film(model) -> None:
    """Start a fresh PPO with unit FiLM scales and trainable scale and shift heads.

    SB3 applies its orthogonal initialization during policy construction.
    Reset only gamma afterwards, before the first training step.
    """
    if model.num_timesteps != 0 or model._n_updates != 0:
        raise ValueError("Neutral initialization requires a fresh PPO model")
    extractor = model.policy.features_extractor
    if type(extractor) is not ConditionalFiLMExtractor or extractor.condition_residual:
        raise ValueError("Neutral initialization requires the standard FiLM extractor")
    for block in (extractor.film_1, extractor.film_2):
        width = block.affine.out_features // 2
        block.affine.weight[:width].zero_()
        block.affine.bias[:width].zero_()


class MatchedConcatExtractor(BaseFeaturesExtractor):
    """Parameter-matched direct-concatenation baseline for the FiLM ablation.

    Unlike :class:`ConditionalFiLMExtractor`, this extractor never separates
    state and requirement variables.  The complete flat observation is passed
    through one ordinary MLP.  With the formal v9 observation (22 variables),
    ``hidden_dim=224`` and ``features_dim=128``, the extractor has 136,352
    trainable parameters versus 136,192 for the FiLM extractor.  Both policies
    then use the same 128-128 actor and critic heads.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        features_dim: int = 128,
        hidden_dim: int = 224,
        hidden_layers: int = 3,
    ):
        super().__init__(observation_space, features_dim)

        input_dim = int(np.prod(observation_space.shape))
        hidden_dim = int(hidden_dim)
        hidden_layers = int(hidden_layers)
        if input_dim <= 0:
            raise ValueError("The flattened observation dimension must be positive")
        if hidden_dim <= 0 or features_dim <= 0:
            raise ValueError("hidden_dim and features_dim must be positive")
        if hidden_layers <= 0:
            raise ValueError("hidden_layers must be positive")

        layers = [
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        ]
        for _ in range(hidden_layers - 1):
            layers.extend(
                [
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                ]
            )
        layers.extend(
            [
                nn.Linear(hidden_dim, features_dim),
                nn.LayerNorm(features_dim),
                nn.SiLU(),
            ]
        )
        self.encoder = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.encoder(observations.float())


def build_film_policy_kwargs(
    env,
    features_dim: int = 128,
    hidden_dim: int = 128,
    pi_vf_hidden: Sequence[int] = (128, 128),
    condition_residual: bool = False,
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
            "condition_residual": bool(condition_residual),
        },
        "net_arch": {
            "pi": list(pi_vf_hidden),
            "vf": list(pi_vf_hidden),
        },
    }


def build_beta_policy_kwargs(*args, **kwargs) -> Dict:
    """Use the same state and condition dimensions as the full FiLM policy."""
    options = build_film_policy_kwargs(*args, **kwargs)
    options["features_extractor_class"] = BetaOnlyExtractor
    return options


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


def build_matched_concat_policy_kwargs(
    features_dim: int = 128,
    hidden_dim: int = 224,
    hidden_layers: int = 3,
    pi_vf_hidden: Sequence[int] = (128, 128),
) -> Dict:
    """Build the frozen parameter-matched direct-concatenation baseline.

    All state and condition variables enter one MLP as an already concatenated
    vector.  The default dimensions are fixed for the formal FiLM ablation and
    keep the total policy parameter count within 0.1% of the v9 FiLM policy.
    """

    return {
        "features_extractor_class": MatchedConcatExtractor,
        "features_extractor_kwargs": {
            "features_dim": int(features_dim),
            "hidden_dim": int(hidden_dim),
            "hidden_layers": int(hidden_layers),
        },
        "net_arch": {
            "pi": list(pi_vf_hidden),
            "vf": list(pi_vf_hidden),
        },
    }
