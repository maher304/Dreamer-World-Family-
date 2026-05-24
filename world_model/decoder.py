from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class VectorDecoder(nn.Module):
    def __init__(self, feat_dim: int, obs_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, obs_dim),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


class ConvDecoder(nn.Module):
    def __init__(self, feat_dim: int, out_channels: int, output_size: int = 64):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(feat_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 256 * 4 * 4),
            nn.ReLU(),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, out_channels, 4, stride=2, padding=1),
        )
        self.output_size = output_size

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        x = self.fc(feat)
        x = x.view(x.shape[0], 256, 4, 4)
        return self.deconv(x)


class Decoder(nn.Module):
    def __init__(self, feat_dim: int, obs_shape: Sequence[int]):
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        if len(self.obs_shape) == 1:
            self.decoder = VectorDecoder(feat_dim, self.obs_shape[0])
        elif len(self.obs_shape) == 3:
            self.decoder = ConvDecoder(feat_dim, self.obs_shape[0])
        else:
            raise ValueError(f"Unsupported observation shape: {self.obs_shape}")

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.decoder(feat)

