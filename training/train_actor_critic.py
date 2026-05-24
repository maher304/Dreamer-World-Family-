from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, Tuple

import torch
import torch.nn.functional as F
from torch.optim import Adam

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.actor import Actor
from agent.critic import Critic
from agent.imagination import ImaginationRollout
from environments.cartpole_env import CartPoleEnv
from family.shared_world_model import SharedWorldModel
from replay_buffer.replay_buffer import ReplayBuffer
from training.train_world_model import collect_random_buffer, one_hot_actions
from world_model.rssm import RSSMState


def posterior_start_state(world_model: SharedWorldModel, batch: Dict[str, torch.Tensor], device: torch.device) -> RSSMState:
    obs = batch["obs"].to(device)
    actions = batch["actions"].to(device)
    action_oh = one_hot_actions(actions, world_model.action_dim)
    obs_targets = obs[:, 1:]
    embeds = world_model.encode(obs_targets.reshape(-1, obs_targets.shape[-1])).view(
        obs_targets.shape[0], obs_targets.shape[1], -1
    )
    _, post = world_model.rssm.observe(embeds, action_oh)
    last = {k: v[:, -1] for k, v in post.items()}
    return RSSMState(deter=last["deter"], stoch=last["stoch"], mean=last["mean"], std=last["std"])


def actor_critic_step(
    world_model: SharedWorldModel,
    actor,
    critic,
    batch: Dict[str, torch.Tensor],
    horizon: int = 5,
    discount: float = 0.99,
    lambda_: float = 0.95,
    entropy_coef: float = 1e-3,
    objective_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    device: torch.device | str = "cpu",
) -> tuple[Dict[str, float], torch.Tensor, torch.Tensor]:
    requires_grad_flags = [p.requires_grad for p in world_model.parameters()]
    try:
        for p in world_model.parameters():
            p.requires_grad_(False)
        actor.train()
        critic.train()

        start_state = posterior_start_state(world_model, batch, torch.device(device))
        imagination = ImaginationRollout(world_model.rssm, actor, world_model.reward_head, world_model.continue_head)
        traj = imagination.rollout(start_state, horizon=horizon, straight_through=True)

        feats = traj.feats
        rewards = traj.rewards
        continues = traj.continues
        values = critic(feats.detach().reshape(-1, feats.shape[-1])).view(feats.shape[0], feats.shape[1])
        bootstrap = critic(feats[:, -1].detach())

        if objective_fn is not None:
            rewards = objective_fn(rewards, continues, feats)

        targets = Critic.lambda_return(rewards, values.detach(), continues, bootstrap.detach(), discount=discount, lambda_=lambda_)
        critic_loss = F.mse_loss(values, targets.detach())

        dist = actor(feats.reshape(-1, feats.shape[-1]))
        if actor.discrete:
            entropy = dist.entropy().view(feats.shape[0], feats.shape[1])
        else:
            entropy = dist.entropy().sum(-1).view(feats.shape[0], feats.shape[1])
        actor_loss = -(targets.mean()) - entropy_coef * entropy.mean()

        return {
            "critic_loss": float(critic_loss.detach().cpu()),
            "actor_loss": float(actor_loss.detach().cpu()),
            "imagined_return": float(targets.mean().detach().cpu()),
        }, critic_loss, actor_loss
    finally:
        for p, requires_grad in zip(world_model.parameters(), requires_grad_flags):
            p.requires_grad_(requires_grad)


def train_actor_critic(
    world_model: SharedWorldModel,
    actor,
    critic,
    buffer: ReplayBuffer,
    updates: int = 50,
    batch_size: int = 16,
    seq_len: int = 16,
    horizon: int = 5,
    lr: float = 3e-4,
    device: str | torch.device = "cpu",
    objective_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> Dict[str, float]:
    actor.to(device)
    critic.to(device)
    actor_opt = Adam(actor.parameters(), lr=lr)
    critic_opt = Adam(critic.parameters(), lr=lr)

    metrics: Dict[str, float] = {}
    world_model.eval()
    for _ in range(updates):
        batch = buffer.sample_sequences(batch_size=batch_size, seq_len=seq_len)
        batch = {k: v.to(device) for k, v in batch.items()}
        metrics, critic_loss, actor_loss = actor_critic_step(
            world_model,
            actor,
            critic,
            batch,
            horizon=horizon,
            objective_fn=objective_fn,
            device=device,
        )
        critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 100.0)
        critic_opt.step()

        actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 100.0)
        actor_opt.step()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the imagination-based actor-critic.")
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=5)
    args = parser.parse_args()

    env = CartPoleEnv()
    buffer = ReplayBuffer(capacity=500)
    collect_random_buffer(env, buffer, episodes=20)

    world_model, _, _ = train_world_model(env=env, buffer=buffer, updates=50)
    actor = Actor(world_model.feat_dim, env.action_dim, discrete=True)
    critic = Critic(world_model.feat_dim)
    metrics = train_actor_critic(world_model, actor, critic, buffer, updates=args.updates, horizon=args.horizon)
    print("Final metrics:", metrics)
    env.close()


if __name__ == "__main__":
    main()
