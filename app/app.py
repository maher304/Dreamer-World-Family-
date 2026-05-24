from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request, url_for

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.actor import Actor
from agent.critic import Critic
from agent.imagination import ImaginationRollout
from environments.cartpole_env import CartPoleConfig, CartPoleEnv
from family.agent_A import AgentA
from family.agent_B import AgentB
from replay_buffer.replay_buffer import ReplayBuffer
from training.train_actor_critic import actor_critic_step, posterior_start_state, train_actor_critic
from training.train_family import policy_divergence, train_family
from training.train_world_model import collect_random_buffer, one_hot_actions, train_world_model


app = Flask(__name__, static_folder="static", template_folder="templates")

GENERATED_ROOT = ROOT / "app" / "static" / "generated"


def ensure_generated_dir(run_id: str) -> Path:
    run_dir = GENERATED_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_reconstruction_plot(world_model, batch, output_path: Path) -> None:
    obs = batch["obs"]
    actions = batch["actions"]
    action_oh = one_hot_actions(actions, world_model.action_dim)
    obs_targets = obs[:, 1:]
    embeds = world_model.encode(obs_targets.reshape(-1, obs_targets.shape[-1])).view(
        obs_targets.shape[0], obs_targets.shape[1], -1
    )
    _, post = world_model.rssm.observe(embeds, action_oh)
    feat = world_model.rssm.feature_from_dict(post).reshape(-1, world_model.feat_dim)
    recon = world_model.decoder(feat).view_as(obs_targets).detach().cpu().numpy()
    target = obs_targets.detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(target[0, :, 0], label="target x")
    ax.plot(recon[0, :, 0], label="recon x")
    ax.set_title("Reconstruction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_latent_plot(world_model, batch, output_path: Path) -> None:
    obs = batch["obs"]
    actions = batch["actions"]
    action_oh = one_hot_actions(actions, world_model.action_dim)
    obs_targets = obs[:, 1:]
    embeds = world_model.encode(obs_targets.reshape(-1, obs_targets.shape[-1])).view(
        obs_targets.shape[0], obs_targets.shape[1], -1
    )
    _, post = world_model.rssm.observe(embeds, action_oh)
    feats = world_model.rssm.feature_from_dict(post).detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(feats[0, :, 0], label="deter[0]")
    ax.plot(feats[0, :, -1], label="stoch[-1]")
    ax.set_title("Latent Trajectory")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_imagination_plot(world_model, actor, critic, batch, output_path: Path) -> float:
    start_state = posterior_start_state(world_model, batch, device=torch.device("cpu"))
    rollout = ImaginationRollout(world_model.rssm, actor, world_model.reward_head, world_model.continue_head)
    traj = rollout.rollout(start_state, horizon=10)
    values = critic(traj.feats.reshape(-1, traj.feats.shape[-1])).view(traj.feats.shape[0], traj.feats.shape[1])
    returns = Critic.lambda_return(
        traj.rewards,
        values,
        traj.continues,
        critic(traj.feats[:, -1]).detach(),
    ).detach().cpu().numpy()[0]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(returns, marker="o")
    ax.set_title("Imagined Return")
    ax.set_xlabel("Horizon")
    ax.set_ylabel("Return")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return float(np.mean(returns))


def evaluate_actor(env: CartPoleEnv, world_model, actor, episodes: int = 3) -> list[float]:
    returns = []
    for _ in range(episodes):
        obs, _ = env.reset()
        state = world_model.rssm.initial_state(1, torch.device("cpu"))
        prev_action = torch.zeros(1, env.action_dim)
        episode_return = 0.0
        for _ in range(env.config.max_steps):
            embed = world_model.encode(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
            _, post = world_model.rssm.obs_step(state, prev_action, embed)
            feat = torch.cat([post.deter, post.stoch], dim=-1)
            action = actor.act(feat, deterministic=True)
            obs, reward, done, _ = env.step(int(action.item()))
            prev_action = torch.nn.functional.one_hot(action.long(), num_classes=env.action_dim).float()
            state = post
            episode_return += reward
            if done:
                break
        returns.append(float(episode_return))
    return returns


def make_demo_buffer(env: CartPoleEnv, episodes: int = 12) -> ReplayBuffer:
    buffer = ReplayBuffer(capacity=200)
    collect_random_buffer(env, buffer, episodes=episodes)
    return buffer


def build_common_context(mode: str) -> Dict[str, Any]:
    env = CartPoleEnv(CartPoleConfig(max_steps=120, seed=0))
    buffer = make_demo_buffer(env, episodes=12)

    if mode == "world":
        world_model, metrics, buffer = train_world_model(env=env, buffer=buffer, updates=8, batch_size=4, seq_len=8)
        actor = Actor(world_model.feat_dim, env.action_dim, discrete=True)
        critic = Critic(world_model.feat_dim)
        batch = buffer.sample_sequences(batch_size=4, seq_len=8)
        run_id = uuid.uuid4().hex
        run_dir = ensure_generated_dir(run_id)
        save_reconstruction_plot(world_model, batch, run_dir / "reconstruction.png")
        save_latent_plot(world_model, batch, run_dir / "latent.png")
        env.close()
        return {
            "mode": mode,
            "title": "World Model Test",
            "metrics": metrics,
            "images": [
                url_for("static", filename=f"generated/{run_id}/reconstruction.png"),
                url_for("static", filename=f"generated/{run_id}/latent.png"),
            ],
        }

    if mode == "imagination":
        world_model, world_metrics, buffer = train_world_model(env=env, buffer=buffer, updates=8, batch_size=4, seq_len=8)
        actor = Actor(world_model.feat_dim, env.action_dim, discrete=True)
        critic = Critic(world_model.feat_dim)
        train_actor_critic(world_model, actor, critic, buffer, updates=8, batch_size=4, seq_len=8, horizon=5)
        batch = buffer.sample_sequences(batch_size=4, seq_len=8)
        run_id = uuid.uuid4().hex
        run_dir = ensure_generated_dir(run_id)
        save_reconstruction_plot(world_model, batch, run_dir / "reconstruction.png")
        save_latent_plot(world_model, batch, run_dir / "latent.png")
        imagined_return = save_imagination_plot(world_model, actor, critic, batch, run_dir / "imagination.png")
        reward_curve = evaluate_actor(env, world_model, actor, episodes=3)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(reward_curve, marker="o")
        ax.set_title("Reward Curve")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Return")
        fig.tight_layout()
        fig.savefig(run_dir / "reward_curve.png")
        plt.close(fig)
        env.close()
        return {
            "mode": mode,
            "title": "Imagination Test",
            "metrics": {**world_metrics, "imagined_return": imagined_return, "reward_mean": float(np.mean(reward_curve))},
            "images": [
                url_for("static", filename=f"generated/{run_id}/reconstruction.png"),
                url_for("static", filename=f"generated/{run_id}/latent.png"),
                url_for("static", filename=f"generated/{run_id}/imagination.png"),
                url_for("static", filename=f"generated/{run_id}/reward_curve.png"),
            ],
        }

    if mode == "family":
        world_model, agent_a, agent_b, buffer, metrics = train_family(updates=8, buffer_episodes=12, world_updates=8, actor_updates=8, horizon=5)
        batch = buffer.sample_sequences(batch_size=4, seq_len=8)
        obs = batch["obs"]
        actions = batch["actions"]
        action_oh = one_hot_actions(actions, env.action_dim)
        embeds = world_model.encode(obs[:, 1:].reshape(-1, obs.shape[-1])).view(obs.shape[0], obs.shape[1] - 1, -1)
        _, post = world_model.rssm.observe(embeds, action_oh)
        feat_batch = torch.cat([post["deter"][:, -1], post["stoch"][:, -1]], dim=-1)
        divergence = policy_divergence(agent_a.actor, agent_b.actor, feat_batch)
        run_id = uuid.uuid4().hex
        run_dir = ensure_generated_dir(run_id)
        save_reconstruction_plot(world_model, batch, run_dir / "reconstruction.png")
        save_latent_plot(world_model, batch, run_dir / "latent.png")
        env.close()
        return {
            "mode": mode,
            "title": "Family Test",
            "metrics": {**metrics, "policy_divergence": divergence},
            "images": [
                url_for("static", filename=f"generated/{run_id}/reconstruction.png"),
                url_for("static", filename=f"generated/{run_id}/latent.png"),
            ],
        }

    env.close()
    raise ValueError(f"Unknown mode: {mode}")


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/run", methods=["POST"])
def run_test():
    mode = request.form.get("mode", "world")
    context = build_common_context(mode)
    return render_template("results.html", **context)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "project": "dreamer-world-family"})


@app.route("/api/run/<mode>", methods=["GET"])
def api_run(mode: str):
    context = build_common_context(mode)
    return jsonify(context)


if __name__ == "__main__":
    import os

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=True)

