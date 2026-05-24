from __future__ import annotations

import numpy as np
import torch

from environments.cartpole_env import CartPoleEnv, CartPoleConfig
from family.shared_world_model import SharedWorldModel
from replay_buffer.replay_buffer import ReplayBuffer
from training.train_world_model import collect_random_buffer, train_world_model, world_model_loss


def test_reconstruction_loss_below_threshold():
    torch.manual_seed(0)
    np.random.seed(0)

    env = CartPoleEnv(CartPoleConfig(max_steps=50, seed=0))
    buffer = ReplayBuffer(capacity=100)
    collect_random_buffer(env, buffer, episodes=8)
    batch = buffer.sample_sequences(batch_size=4, seq_len=8)

    initial_model = SharedWorldModel(env.obs_shape, env.action_dim)
    initial_loss, _ = world_model_loss(initial_model, batch)

    trained_model, metrics, _ = train_world_model(env=env, buffer=buffer, updates=15, batch_size=4, seq_len=8)
    final_loss, _ = world_model_loss(trained_model, batch)

    assert final_loss.item() < initial_loss.item()
    assert metrics["recon_loss"] < 1.0
    env.close()

