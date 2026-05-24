from __future__ import annotations

import torch
from torch import nn


class Critic(nn.Module):
    """Value function that operates on latent imagination features."""

    def __init__(self, feat_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat).squeeze(-1)

    @staticmethod
    def lambda_return(
        rewards: torch.Tensor,
        values: torch.Tensor,
        continues: torch.Tensor,
        bootstrap: torch.Tensor,
        discount: float = 0.99,
        lambda_: float = 0.95,
    ) -> torch.Tensor:
        """Compute lambda-return over imagined trajectories.

        Args:
            rewards: [B, H]
            values: [B, H]
            continues: [B, H]
            bootstrap: [B]
        """
        returns = []
        next_value = bootstrap
        for t in reversed(range(rewards.shape[1])):
            target = rewards[:, t] + discount * continues[:, t] * (
                (1.0 - lambda_) * values[:, t] + lambda_ * next_value
            )
            returns.append(target)
            next_value = target
        returns.reverse()
        return torch.stack(returns, dim=1)

