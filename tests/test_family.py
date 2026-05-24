from __future__ import annotations

import numpy as np
import torch

from agent.actor import Actor
from agent.critic import Critic
from environments.cartpole_env import CartPoleEnv, CartPoleConfig
from family.agent_A import AgentA
from family.agent_B import AgentB
from replay_buffer.replay_buffer import ReplayBuffer
from training.train_actor_critic import train_actor_critic
from training.train_world_model import collect_random_buffer, train_world_model, one_hot_actions
from training.train_family import policy_divergence


def test_family_policies_diverge():
    torch.manual_seed(3)
    np.random.seed(3)

    env = CartPoleEnv(CartPoleConfig(max_steps=50, seed=3))
    buffer = ReplayBuffer(capacity=100)
    collect_random_buffer(env, buffer, episodes=10)
    world_model, _, _ = train_world_model(env=env, buffer=buffer, updates=20, batch_size=4, seq_len=8)

    agent_a = AgentA(world_model, action_dim=env.action_dim, discrete=True)
    agent_b = AgentB(world_model, action_dim=env.action_dim, discrete=True)
    agent_b.actor.load_state_dict(agent_a.actor.state_dict())
    agent_b.critic.load_state_dict(agent_a.critic.state_dict())

    batch = buffer.sample_sequences(batch_size=4, seq_len=8)
    obs = batch["obs"]
    actions = batch["actions"]
    action_oh = one_hot_actions(actions, env.action_dim)
    embeds = world_model.encode(obs[:, 1:].reshape(-1, obs.shape[-1])).view(obs.shape[0], obs.shape[1] - 1, -1)
    _, post = world_model.rssm.observe(embeds, action_oh)
    feat_batch = torch.cat([post["deter"][:, -1], post["stoch"][:, -1]], dim=-1)
    before = policy_divergence(agent_a.actor, agent_b.actor, feat_batch)

    train_actor_critic(
        world_model,
        agent_a.actor,
        agent_a.critic,
        buffer,
        updates=20,
        batch_size=4,
        seq_len=8,
        horizon=5,
        objective_fn=lambda r, c, f: agent_a.shaped_reward(r, c),
    )
    train_actor_critic(
        world_model,
        agent_b.actor,
        agent_b.critic,
        buffer,
        updates=20,
        batch_size=4,
        seq_len=8,
        horizon=5,
        objective_fn=lambda r, c, f: agent_b.shaped_reward(r, c, f),
    )

    after = policy_divergence(agent_a.actor, agent_b.actor, feat_batch)
    assert after > before
    env.close()

