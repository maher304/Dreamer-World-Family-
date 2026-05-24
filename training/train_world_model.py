from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environments.cartpole_env import CartPoleEnv
from family.shared_world_model import SharedWorldModel
from replay_buffer.replay_buffer import ReplayBuffer


def one_hot_actions(actions: torch.Tensor, action_dim: int) -> torch.Tensor:
    return F.one_hot(actions.long(), num_classes=action_dim).float()


def collect_random_buffer(env: CartPoleEnv, buffer: ReplayBuffer, episodes: int = 20) -> None:
    for _ in range(episodes):
        episode = env.collect_episode(lambda _obs: env.action_space.sample())
        buffer.add_episode(
            episode["obs"],
            episode["actions"],
            episode["rewards"],
            episode["dones"],
            episode["next_obs"],
        )


def world_model_loss(
    world_model: SharedWorldModel,
    batch: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    obs = batch["obs"]
    actions = batch["actions"]
    rewards = batch["rewards"]
    dones = batch["dones"]

    action_oh = one_hot_actions(actions, world_model.action_dim)
    obs_targets = obs[:, 1:]
    embeds = world_model.encode(obs_targets.reshape(-1, obs_targets.shape[-1])).view(
        obs_targets.shape[0], obs_targets.shape[1], -1
    )
    prior, post = world_model.rssm.observe(embeds, action_oh)
    feat = world_model.rssm.feature_from_dict(post)

    flat_feat = feat.reshape(-1, feat.shape[-1])
    recon = world_model.decoder(flat_feat).view_as(obs_targets)
    reward_pred = world_model.reward_head(flat_feat).view_as(rewards)
    continue_pred = world_model.continue_head(flat_feat).view_as(dones)

    recon_loss = F.mse_loss(recon, obs_targets)
    reward_loss = F.mse_loss(reward_pred, rewards)
    continue_target = 1.0 - dones
    continue_loss = F.mse_loss(continue_pred, continue_target)
    kl_loss = world_model.rssm.kl_divergence(prior, post)

    total = recon_loss + reward_loss + continue_loss + 0.1 * kl_loss
    metrics = {
        "recon_loss": float(recon_loss.detach().cpu()),
        "reward_loss": float(reward_loss.detach().cpu()),
        "continue_loss": float(continue_loss.detach().cpu()),
        "kl_loss": float(kl_loss.detach().cpu()),
        "total_loss": float(total.detach().cpu()),
    }
    return total, metrics


def train_world_model(
    env: CartPoleEnv | None = None,
    buffer: ReplayBuffer | None = None,
    updates: int = 50,
    batch_size: int = 16,
    seq_len: int = 16,
    lr: float = 3e-4,
    device: str | torch.device = "cpu",
) -> Tuple[SharedWorldModel, Dict[str, float], ReplayBuffer]:
    env = env or CartPoleEnv()
    buffer = buffer or ReplayBuffer(capacity=500)
    if len(buffer) < 4:
        collect_random_buffer(env, buffer, episodes=20)

    world_model = SharedWorldModel(env.obs_shape, env.action_dim).to(device)
    optimizer = Adam(world_model.parameters(), lr=lr)

    last_metrics: Dict[str, float] = {}
    world_model.train()
    for _ in range(updates):
        batch = buffer.sample_sequences(batch_size=batch_size, seq_len=seq_len)
        batch = {k: v.to(device) for k, v in batch.items()}
        loss, metrics = world_model_loss(world_model, batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(world_model.parameters(), 100.0)
        optimizer.step()
        last_metrics = metrics
    return world_model, last_metrics, buffer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Dreamer world model on CartPole.")
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=16)
    args = parser.parse_args()

    env = CartPoleEnv()
    world_model, metrics, _ = train_world_model(env=env, updates=args.updates, batch_size=args.batch_size, seq_len=args.seq_len)
    print("Final metrics:", metrics)
    env.close()


if __name__ == "__main__":
    main()

