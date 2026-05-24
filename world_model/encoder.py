from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn


def _flatten_obs(obs: torch.Tensor) -> torch.Tensor:
    if obs.dim() == 1:
        return obs.unsqueeze(0)
    return obs


class VectorEncoder(nn.Module):
    def __init__(self, obs_dim: int, latent_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs = _flatten_obs(obs)
        return self.net(obs.float())


class ConvEncoder(nn.Module):
    def __init__(self, in_channels: int, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.proj = None
        self.latent_dim = latent_dim

    def _build_proj(self, obs: torch.Tensor) -> None:
        with torch.no_grad():
            flat_dim = self.net(obs).shape[-1]
        self.proj = nn.Sequential(
            nn.Linear(flat_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 3:
            obs = obs.unsqueeze(0)
        obs = obs.float()
        if self.proj is None:
            self._build_proj(obs)
            self.proj = self.proj.to(obs.device)
        return self.proj(self.net(obs))


class Encoder(nn.Module):
    """Observation encoder used by the Dreamer-style world model.

    The module supports two common observation types:
    - vector observations such as CartPole
    - image observations with channel-first tensors
    """

    def __init__(self, obs_shape: Sequence[int], latent_dim: int = 1024):
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        self.latent_dim = latent_dim
        if len(self.obs_shape) == 1:
            self.encoder = VectorEncoder(self.obs_shape[0], latent_dim)
        elif len(self.obs_shape) == 3:
            self.encoder = ConvEncoder(self.obs_shape[0], latent_dim)
        else:
            raise ValueError(f"Unsupported observation shape: {self.obs_shape}")

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

