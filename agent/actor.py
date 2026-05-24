from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch import nn
from torch.distributions import Categorical, Normal


@dataclass
class ActionDistribution:
    dist: torch.distributions.Distribution
    is_discrete: bool
    logits: torch.Tensor | None = None

    def sample(self, straight_through: bool = False) -> torch.Tensor:
        if self.is_discrete and straight_through:
            if self.logits is None:
                raise ValueError("Straight-through sampling requires logits.")
            return torch.nn.functional.gumbel_softmax(self.logits, hard=True)
        action = self.dist.sample()
        return action

    def rsample(self) -> torch.Tensor:
        if hasattr(self.dist, "rsample"):
            return self.dist.rsample()
        return self.dist.sample()

    def log_prob(self, action: torch.Tensor) -> torch.Tensor:
        if self.is_discrete:
            return self.dist.log_prob(action.long())
        return self.dist.log_prob(action).sum(-1)

    def entropy(self) -> torch.Tensor:
        return self.dist.entropy()


class Actor(nn.Module):
    """Stochastic policy head trained from imagined rollouts only."""

    def __init__(
        self,
        feat_dim: int,
        action_dim: int,
        discrete: bool = True,
        hidden_dim: int = 256,
        min_std: float = 0.1,
        init_std: float = 1.0,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.discrete = discrete
        self.min_std = min_std
        self.init_std = init_std
        self.trunk = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
        )
        if discrete:
            self.head = nn.Linear(hidden_dim, action_dim)
        else:
            self.mean_head = nn.Linear(hidden_dim, action_dim)
            self.std_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, feat: torch.Tensor) -> ActionDistribution:
        x = self.trunk(feat)
        if self.discrete:
            logits = self.head(x)
            return ActionDistribution(Categorical(logits=logits), is_discrete=True, logits=logits)
        mean = self.mean_head(x)
        std = torch.nn.functional.softplus(self.std_head(x)) + self.min_std
        dist = Normal(mean, std)
        return ActionDistribution(dist, is_discrete=False)

    def act(self, feat: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        dist = self.forward(feat)
        if deterministic:
            if self.discrete:
                return torch.argmax(dist.logits, dim=-1)
            return dist.dist.mean
        if self.discrete:
            return dist.sample()
        return dist.rsample()
