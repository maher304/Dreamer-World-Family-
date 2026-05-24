from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from agent.actor import Actor
from world_model.rssm import RSSM, RSSMState
from world_model.reward_head import RewardHead
from world_model.continue_head import ContinueHead


@dataclass
class ImaginedTrajectories:
    feats: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    continues: torch.Tensor
    values: torch.Tensor


class ImaginationRollout:
    """Roll out latent trajectories through the RSSM using the actor."""

    def __init__(
        self,
        rssm: RSSM,
        actor: Actor,
        reward_head: RewardHead,
        continue_head: ContinueHead,
    ):
        self.rssm = rssm
        self.actor = actor
        self.reward_head = reward_head
        self.continue_head = continue_head

    def rollout(self, start_state: RSSMState, horizon: int, straight_through: bool = True) -> ImaginedTrajectories:
        state = start_state
        feats = []
        actions = []
        rewards = []
        continues = []
        values = []
        for _ in range(horizon):
            feat = torch.cat([state.deter, state.stoch], dim=-1)
            action_dist = self.actor(feat)
            action = action_dist.sample(straight_through=straight_through and self.actor.discrete)
            if self.actor.discrete:
                if action.dim() == feat.dim():
                    action_onehot = action
                else:
                    action_onehot = torch.nn.functional.one_hot(action.long(), num_classes=self.actor.action_dim).float()
            else:
                action_onehot = action
            prior, _ = self.rssm.obs_step(state, action_onehot, embed=None)
            prior_feat = torch.cat([prior.deter, prior.stoch], dim=-1)
            feats.append(prior_feat)
            actions.append(action_onehot)
            rewards.append(self.reward_head(prior_feat))
            continues.append(self.continue_head(prior_feat))
            values.append(torch.zeros_like(rewards[-1]))
            state = prior
        return ImaginedTrajectories(
            feats=torch.stack(feats, dim=1),
            actions=torch.stack(actions, dim=1),
            rewards=torch.stack(rewards, dim=1),
            continues=torch.stack(continues, dim=1),
            values=torch.stack(values, dim=1),
        )

    @staticmethod
    def imagined_returns(trajectories: ImaginedTrajectories, bootstrap: torch.Tensor, discount: float = 0.99, lambda_: float = 0.95) -> torch.Tensor:
        return RSSMReturnHelper.lambda_return(trajectories.rewards, trajectories.values, trajectories.continues, bootstrap, discount, lambda_)


class RSSMReturnHelper:
    @staticmethod
    def lambda_return(rewards, values, continues, bootstrap, discount=0.99, lambda_=0.95):
        from agent.critic import Critic

        return Critic.lambda_return(rewards, values, continues, bootstrap, discount=discount, lambda_=lambda_)
