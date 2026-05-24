from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import nn
from torch.distributions import Normal
import torch.nn.functional as F


@dataclass
class RSSMState:
    deter: torch.Tensor
    stoch: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor

    def feature(self) -> torch.Tensor:
        return torch.cat([self.deter, self.stoch], dim=-1)


class RSSM(nn.Module):
    """Recurrent State-Space Model inspired by Dreamer.

    The model maintains a deterministic recurrent state and a stochastic latent
    state. The prior is predicted from the previous state and action, while the
    posterior conditions on the encoded observation embedding.
    """

    def __init__(
        self,
        action_dim: int,
        embed_dim: int,
        deter_dim: int = 200,
        stoch_dim: int = 32,
        hidden_dim: int = 200,
        min_std: float = 0.1,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.hidden_dim = hidden_dim
        self.min_std = min_std

        self.input_layer = nn.Linear(stoch_dim + action_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, deter_dim)
        self.prior_net = nn.Sequential(
            nn.Linear(deter_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
        )
        self.prior_mean = nn.Linear(hidden_dim, stoch_dim)
        self.prior_std = nn.Linear(hidden_dim, stoch_dim)

        self.post_net = nn.Sequential(
            nn.Linear(deter_dim + embed_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
        )
        self.post_mean = nn.Linear(hidden_dim, stoch_dim)
        self.post_std = nn.Linear(hidden_dim, stoch_dim)

    def initial_state(self, batch_size: int, device: torch.device) -> RSSMState:
        deter = torch.zeros(batch_size, self.deter_dim, device=device)
        stoch = torch.zeros(batch_size, self.stoch_dim, device=device)
        mean = torch.zeros(batch_size, self.stoch_dim, device=device)
        std = torch.ones(batch_size, self.stoch_dim, device=device)
        return RSSMState(deter=deter, stoch=stoch, mean=mean, std=std)

    def _dist(self, hidden: torch.Tensor, mean_layer: nn.Linear, std_layer: nn.Linear) -> Tuple[torch.Tensor, torch.Tensor, Normal]:
        mean = mean_layer(hidden)
        std = F.softplus(std_layer(hidden)) + self.min_std
        dist = Normal(mean, std)
        return mean, std, dist

    def _sample(self, dist: Normal) -> torch.Tensor:
        return dist.rsample()

    def obs_step(
        self,
        prev_state: RSSMState,
        action: torch.Tensor,
        embed: torch.Tensor | None = None,
    ) -> Tuple[RSSMState, RSSMState]:
        """One RSSM step returning prior and posterior states.

        Args:
            prev_state: previous posterior state.
            action: one-hot or continuous action tensor.
            embed: observation embedding. If provided, posterior is computed.
        """
        x = torch.cat([prev_state.stoch, action], dim=-1)
        x = self.input_layer(x)
        deter = self.gru(x, prev_state.deter)

        prior_hidden = self.prior_net(deter)
        prior_mean, prior_std, prior_dist = self._dist(prior_hidden, self.prior_mean, self.prior_std)
        prior_stoch = self._sample(prior_dist)
        prior = RSSMState(deter=deter, stoch=prior_stoch, mean=prior_mean, std=prior_std)

        if embed is None:
            return prior, prior

        post_input = torch.cat([deter, embed], dim=-1)
        post_hidden = self.post_net(post_input)
        post_mean, post_std, post_dist = self._dist(post_hidden, self.post_mean, self.post_std)
        post_stoch = self._sample(post_dist)
        posterior = RSSMState(deter=deter, stoch=post_stoch, mean=post_mean, std=post_std)
        return prior, posterior

    def observe(
        self,
        embeds: torch.Tensor,
        actions: torch.Tensor,
        init_state: RSSMState | None = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Encode a sequence of embeddings and actions into RSSM states."""
        batch_size, seq_len = embeds.shape[0], embeds.shape[1]
        device = embeds.device
        state = init_state or self.initial_state(batch_size, device)
        priors = []
        posts = []
        for t in range(seq_len):
            prior, post = self.obs_step(state, actions[:, t], embeds[:, t])
            priors.append(prior)
            posts.append(post)
            state = post
        return self._stack_states(priors), self._stack_states(posts)

    def imagine(
        self,
        actions: torch.Tensor,
        init_state: RSSMState,
    ) -> Dict[str, torch.Tensor]:
        """Roll out the prior dynamics for imagined trajectories."""
        batch_size, horizon = actions.shape[0], actions.shape[1]
        state = init_state
        states = []
        for t in range(horizon):
            prior, _ = self.obs_step(state, actions[:, t], embed=None)
            states.append(prior)
            state = prior
        return self._stack_states(states)

    def _stack_states(self, states: list[RSSMState]) -> Dict[str, torch.Tensor]:
        return {
            "deter": torch.stack([s.deter for s in states], dim=1),
            "stoch": torch.stack([s.stoch for s in states], dim=1),
            "mean": torch.stack([s.mean for s in states], dim=1),
            "std": torch.stack([s.std for s in states], dim=1),
        }

    @staticmethod
    def kl_divergence(prior: Dict[str, torch.Tensor], posterior: Dict[str, torch.Tensor]) -> torch.Tensor:
        prior_dist = Normal(prior["mean"], prior["std"])
        post_dist = Normal(posterior["mean"], posterior["std"])
        kl = torch.distributions.kl_divergence(post_dist, prior_dist)
        return kl.mean()

    @staticmethod
    def feature_from_dict(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([state_dict["deter"], state_dict["stoch"]], dim=-1)

