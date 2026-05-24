from __future__ import annotations

import numpy as np
import torch

from agent.actor import Actor
from agent.critic import Critic
from environments.cartpole_env import CartPoleEnv, CartPoleConfig
from replay_buffer.replay_buffer import ReplayBuffer
from training.train_actor_critic import actor_critic_step, train_actor_critic
from training.train_world_model import collect_random_buffer, train_world_model


def test_imagined_returns_improve():
    torch.manual_seed(2)
    np.random.seed(2)

    env = CartPoleEnv(CartPoleConfig(max_steps=50, seed=2))
    buffer = ReplayBuffer(capacity=100)
    collect_random_buffer(env, buffer, episodes=10)
    world_model, _, _ = train_world_model(env=env, buffer=buffer, updates=20, batch_size=4, seq_len=8)

    actor = Actor(world_model.feat_dim, env.action_dim, discrete=True)
    critic = Critic(world_model.feat_dim)
    batch = buffer.sample_sequences(batch_size=4, seq_len=8)

    before_metrics, _, _ = actor_critic_step(world_model, actor, critic, batch, horizon=5, device="cpu")
    train_actor_critic(world_model, actor, critic, buffer, updates=20, batch_size=4, seq_len=8, horizon=5)
    after_metrics, _, _ = actor_critic_step(world_model, actor, critic, batch, horizon=5, device="cpu")

    assert after_metrics["imagined_return"] > before_metrics["imagined_return"]
    env.close()

