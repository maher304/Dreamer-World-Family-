from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

from world_model.encoder import Encoder
from world_model.rssm import RSSM
from world_model.decoder import Decoder
from world_model.reward_head import RewardHead
from world_model.continue_head import ContinueHead


class SharedWorldModel(nn.Module):
    """Container for the shared Dreamer-style world model."""

    def __init__(
        self,
        obs_shape: Sequence[int],
        action_dim: int,
        embed_dim: int = 1024,
        deter_dim: int = 200,
        stoch_dim: int = 32,
    ):
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim

        self.encoder = Encoder(self.obs_shape, latent_dim=embed_dim)
        self.rssm = RSSM(action_dim=action_dim, embed_dim=embed_dim, deter_dim=deter_dim, stoch_dim=stoch_dim)
        feat_dim = deter_dim + stoch_dim
        self.decoder = Decoder(feat_dim=feat_dim, obs_shape=self.obs_shape)
        self.reward_head = RewardHead(feat_dim)
        self.continue_head = ContinueHead(feat_dim)

    @property
    def feat_dim(self) -> int:
        return self.deter_dim + self.stoch_dim

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def world_step(self, obs_embed: torch.Tensor, prev_state, action: torch.Tensor):
        return self.rssm.obs_step(prev_state, action, obs_embed)

