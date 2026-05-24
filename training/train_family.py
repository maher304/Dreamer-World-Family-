from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.actor import Actor
from agent.critic import Critic
from environments.cartpole_env import CartPoleEnv
from family.agent_A import AgentA
from family.agent_B import AgentB
from family.shared_world_model import SharedWorldModel
from replay_buffer.replay_buffer import ReplayBuffer
from training.train_actor_critic import train_actor_critic
from training.train_world_model import collect_random_buffer, train_world_model


def policy_divergence(actor_a: Actor, actor_b: Actor, feat_batch: torch.Tensor) -> float:
    dist_a = actor_a(feat_batch)
    dist_b = actor_b(feat_batch)
    if actor_a.discrete and actor_b.discrete:
        pa = dist_a.dist.probs
        pb = dist_b.dist.probs
        kl = (pa * (pa.clamp_min(1e-8).log() - pb.clamp_min(1e-8).log())).sum(-1)
        return float(kl.mean().detach().cpu())
    return float(F.mse_loss(dist_a.dist.mean, dist_b.dist.mean).detach().cpu())


def train_family(
    updates: int = 50,
    buffer_episodes: int = 20,
    world_updates: int | None = None,
    actor_updates: int | None = None,
    horizon: int = 5,
    device: str | torch.device = "cpu",
) -> Tuple[SharedWorldModel, AgentA, AgentB, ReplayBuffer, Dict[str, float]]:
    world_updates = updates if world_updates is None else world_updates
    actor_updates = updates if actor_updates is None else actor_updates
    env = CartPoleEnv()
    buffer = ReplayBuffer(capacity=500)
    collect_random_buffer(env, buffer, episodes=buffer_episodes)

    world_model, _, _ = train_world_model(env=env, buffer=buffer, updates=world_updates, device=device)
    agent_a = AgentA(world_model, action_dim=env.action_dim, discrete=True)
    agent_b = AgentB(world_model, action_dim=env.action_dim, discrete=True)
    agent_b.actor.load_state_dict(agent_a.actor.state_dict())
    agent_b.critic.load_state_dict(agent_a.critic.state_dict())

    objective_a = lambda r, c, f: agent_a.shaped_reward(r, c)
    objective_b = lambda r, c, f: agent_b.shaped_reward(r, c, f)

    metrics_a = train_actor_critic(
        world_model,
        agent_a.actor,
        agent_a.critic,
        buffer,
        updates=actor_updates,
        horizon=horizon,
        device=device,
        objective_fn=objective_a,
    )
    metrics_b = train_actor_critic(
        world_model,
        agent_b.actor,
        agent_b.critic,
        buffer,
        updates=actor_updates,
        horizon=horizon,
        device=device,
        objective_fn=objective_b,
    )

    batch = buffer.sample_sequences(batch_size=8, seq_len=8)
    obs = batch["obs"]
    actions = batch["actions"]
    action_oh = F.one_hot(actions.long(), num_classes=env.action_dim).float()
    embeds = world_model.encode(obs[:, 1:].reshape(-1, obs.shape[-1])).view(obs.shape[0], obs.shape[1] - 1, -1)
    _, post = world_model.rssm.observe(embeds, action_oh)
    feat_batch = torch.cat([post["deter"][:, -1], post["stoch"][:, -1]], dim=-1)
    divergence = policy_divergence(agent_a.actor, agent_b.actor, feat_batch)

    metrics = {
        "agent_a_imagined_return": metrics_a.get("imagined_return", 0.0),
        "agent_b_imagined_return": metrics_b.get("imagined_return", 0.0),
        "policy_divergence": divergence,
    }
    env.close()
    return world_model, agent_a, agent_b, buffer, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Dreamer family of agents.")
    parser.add_argument("--updates", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=5)
    args = parser.parse_args()
    _, _, _, _, metrics = train_family(updates=args.updates, horizon=args.horizon)
    print("Final metrics:", metrics)


if __name__ == "__main__":
    main()
