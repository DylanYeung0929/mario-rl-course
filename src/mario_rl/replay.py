"""Uniform experience replay stored as uint8 stacked observations.

Memory (default capacity 50,000; stack=4, 84x84):

    obs      : 50,000 * 4 * 84 * 84 * 1 byte = 1.411 GB
    next_obs : same                          = 1.411 GB
    scalars  : ~ (int64 + float32 + 2*uint8) ~ 0.7 MB
    total    : ~2.82 GB RAM, no disk usage unless checkpoints copy it.

A transition stores ``terminated`` and ``truncated`` separately.  The target
network uses ``terminated`` only: a time-limit truncation bootstraps from the
final observation, a real game-over/clear does not.
"""
from __future__ import annotations

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape: tuple[int, int, int] = (4, 84, 84)):
        self.capacity = int(capacity)
        self.obs = np.empty((self.capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.empty((self.capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.empty(self.capacity, dtype=np.int64)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.terminated = np.empty(self.capacity, dtype=np.uint8)
        self.truncated = np.empty(self.capacity, dtype=np.uint8)
        self.pos = 0
        self.size = 0

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> None:
        i = self.pos
        self.obs[i] = obs
        self.next_obs[i] = next_obs
        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.terminated[i] = bool(terminated)
        self.truncated[i] = bool(truncated)
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        if self.size < batch_size:
            raise ValueError(f"replay has {self.size} transitions < batch {batch_size}")
        idx = rng.integers(0, self.size, size=batch_size)
        return {
            "obs": self.obs[idx],
            "action": self.actions[idx],
            "reward": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "terminated": self.terminated[idx],
        }

    def __len__(self) -> int:
        return self.size

    @staticmethod
    def memory_bytes(capacity: int, obs_shape: tuple[int, int, int] = (4, 84, 84)) -> int:
        per_obs = int(np.prod(obs_shape))
        return capacity * (2 * per_obs + 8 + 4 + 1 + 1)
