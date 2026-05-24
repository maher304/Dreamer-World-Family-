from __future__ import annotations

from dataclasses import dataclass

import torch

from agent.actor import Actor
from agent.critic import Critic
from agent.imagination import ImaginationRollout
from family.shared_world_model import SharedWorldModel


@dataclass
class AgentObjective:
    reward_scale: float
    continuation_scale: float
    exploration_scale: float


class AgentB:
    """Novelty-driven policy.

    Agent B adds an intrinsic bonus based on latent feature magnitude changes.
    """

    def __init__(self, shared_world_model: SharedWorldModel, action_dim: int, discrete: bool = True):
        self.world_model = shared_world_model
        self.actor = Actor(shared_world_model.feat_dim, action_dim, discrete=discrete)
        self.critic = Critic(shared_world_model.feat_dim)
        self.imagination = ImaginationRollout(
            shared_world_model.rssm,
            self.actor,
            shared_world_model.reward_head,
            shared_world_model.continue_head,
        )
        self.objective = AgentObjective(reward_scale=0.7, continuation_scale=0.3, exploration_scale=0.5)

    def intrinsic_bonus(self, feats: torch.Tensor) -> torch.Tensor:
        if feats.shape[1] <= 1:
            return torch.zeros(feats.shape[0], feats.shape[1], device=feats.device, dtype=feats.dtype)
        delta = feats[:, 1:] - feats[:, :-1]
        novelty = delta.pow(2).mean(dim=-1)
        bonus = torch.cat([novelty[:, :1], novelty], dim=1)
        return bonus

    def shaped_reward(self, reward: torch.Tensor, continue_prob: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        bonus = self.intrinsic_bonus(feats)
        return (
            self.objective.reward_scale * reward
            + self.objective.continuation_scale * continue_prob
            + self.objective.exploration_scale * bonus
        )
