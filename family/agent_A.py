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


class AgentA:
    """Survival-oriented policy.

    Agent A emphasizes immediate reward plus continuation probability.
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
        self.objective = AgentObjective(reward_scale=1.0, continuation_scale=1.0, exploration_scale=0.0)

    def shaped_reward(self, reward: torch.Tensor, continue_prob: torch.Tensor) -> torch.Tensor:
        return self.objective.reward_scale * reward + self.objective.continuation_scale * continue_prob

