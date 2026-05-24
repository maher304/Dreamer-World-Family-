from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence

import numpy as np
import torch


@dataclass
class Trajectory:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    next_obs: np.ndarray
    latents: Optional[np.ndarray] = None


class ReplayBuffer:
    """Simple trajectory replay buffer with optional latent storage."""

    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.buffer: Deque[Trajectory] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.buffer)

    def add_episode(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        next_obs: np.ndarray,
        latents: Optional[np.ndarray] = None,
    ) -> None:
        self.buffer.append(
            Trajectory(
                obs=np.asarray(obs),
                actions=np.asarray(actions),
                rewards=np.asarray(rewards),
                dones=np.asarray(dones),
                next_obs=np.asarray(next_obs),
                latents=None if latents is None else np.asarray(latents),
            )
        )

    def sample_sequences(self, batch_size: int, seq_len: int) -> Dict[str, torch.Tensor]:
        assert len(self.buffer) > 0, "Replay buffer is empty."
        episodes = [self.buffer[np.random.randint(len(self.buffer))] for _ in range(batch_size)]
        obs_batch, action_batch, reward_batch, done_batch, next_obs_batch = [], [], [], [], []
        for ep in episodes:
            episode_len = len(ep.actions)
            max_start = max(1, episode_len - seq_len)
            start = np.random.randint(0, max_start)
            end = start + seq_len
            obs_seq = ep.obs[start : end + 1]
            action_seq = ep.actions[start:end]
            reward_seq = ep.rewards[start:end]
            done_seq = ep.dones[start:end]
            next_obs_seq = ep.next_obs[start : end + 1]

            def pad(arr, target_len, axis=0):
                if len(arr) >= target_len:
                    return arr[:target_len]
                pad_len = target_len - len(arr)
                pad_value = arr[-1] if len(arr) > 0 else 0
                pad_shape = list(arr.shape)
                pad_shape[axis] = pad_len
                pad_block = np.broadcast_to(np.asarray(pad_value), pad_shape).copy()
                return np.concatenate([arr, pad_block], axis=axis)

            obs_batch.append(pad(obs_seq, seq_len + 1))
            action_batch.append(pad(action_seq, seq_len))
            reward_batch.append(pad(reward_seq, seq_len))
            done_batch.append(pad(done_seq, seq_len))
            next_obs_batch.append(pad(next_obs_seq, seq_len + 1))
        return {
            "obs": torch.tensor(np.stack(obs_batch), dtype=torch.float32),
            "actions": torch.tensor(np.stack(action_batch), dtype=torch.float32),
            "rewards": torch.tensor(np.stack(reward_batch), dtype=torch.float32),
            "dones": torch.tensor(np.stack(done_batch), dtype=torch.float32),
            "next_obs": torch.tensor(np.stack(next_obs_batch), dtype=torch.float32),
        }

    def sample_latent_sequences(self, batch_size: int, seq_len: int) -> Optional[Dict[str, torch.Tensor]]:
        candidates = [ep for ep in self.buffer if ep.latents is not None]
        if not candidates:
            return None
        episodes = [candidates[np.random.randint(len(candidates))] for _ in range(batch_size)]
        latent_batch = []
        for ep in episodes:
            max_start = max(1, len(ep.latents) - seq_len)
            start = np.random.randint(0, max_start)
            latent_batch.append(ep.latents[start : start + seq_len])
        return {"latents": torch.tensor(np.stack(latent_batch), dtype=torch.float32)}
