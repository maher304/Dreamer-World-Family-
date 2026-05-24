from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import gymnasium as gym
import numpy as np


@dataclass
class CartPoleConfig:
    max_steps: int = 500
    seed: int = 42


class CartPoleEnv:
    """Gymnasium CartPole-v1 wrapper used throughout the project."""

    def __init__(self, config: CartPoleConfig | None = None):
        self.config = config or CartPoleConfig()
        self.env = gym.make("CartPole-v1")
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space

    @property
    def obs_shape(self) -> Tuple[int, ...]:
        return tuple(self.observation_space.shape)

    @property
    def action_dim(self) -> int:
        return self.action_space.n

    def reset(self):
        obs, info = self.env.reset(seed=self.config.seed)
        return obs.astype(np.float32), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        done = terminated or truncated
        return obs.astype(np.float32), float(reward), done, info

    def close(self):
        self.env.close()

    def collect_episode(self, policy_fn, max_steps: int | None = None):
        max_steps = max_steps or self.config.max_steps
        obs, _ = self.reset()
        observations = [obs]
        actions, rewards, dones = [], [], []
        next_obs = []
        for _ in range(max_steps):
            action = policy_fn(obs)
            nobs, reward, done, _ = self.step(action)
            actions.append(action)
            rewards.append(reward)
            dones.append(float(done))
            next_obs.append(nobs)
            observations.append(nobs)
            obs = nobs
            if done:
                break
        return {
            "obs": np.asarray(observations, dtype=np.float32),
            "actions": np.asarray(actions),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "dones": np.asarray(dones, dtype=np.float32),
            "next_obs": np.asarray(next_obs, dtype=np.float32),
        }

